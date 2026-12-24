use execution_tape::vm::Trap;
use tiny_basic::compiler::{TRAP_BAD_NEXT, TRAP_BAD_RETURN, TRAP_BAD_TARGET, compile_program};
use tiny_basic::parser::parse_program;
use tiny_basic::runtime::{BasicHostState, run_compiled, run_source_captured};

#[test]
fn print_arithmetic_precedence_and_negation() {
    let src = "\
10 PRINT 3 + 2 * 5
20 PRINT (3 + 2) * 5
30 PRINT -7 + 10
40 PRINT 20 / 3
50 END
";
    let out = run_source_captured(src, []).unwrap();
    assert_eq!(out, "13\n25\n3\n6\n");
}

#[test]
fn sixteen_bit_signed_wraparound() {
    let src = "\
10 LET A = 32767
20 LET A = A + 1
30 PRINT A
40 LET B = -32768
50 LET B = B - 1
60 PRINT B
";
    let out = run_source_captured(src, []).unwrap();
    assert_eq!(out, "-32768\n32767\n");
}

#[test]
fn goto_if_all_relops_and_loop() {
    let src = "\
10 LET S = 0
20 LET I = 1
30 IF I > 5 THEN GOTO 70
40 LET S = S + I
50 LET I = I + 1
60 GOTO 30
70 IF S = 15 THEN PRINT 'SUM=15'
80 IF S <> 15 THEN PRINT 'BAD'
90 IF S >< 10 THEN PRINT 'NE_OK'
100 IF S <= 15 THEN PRINT 'LE_OK'
110 IF S >= 15 THEN PRINT 'GE_OK'
120 IF S < 20 THEN PRINT 'LT_OK'
";
    let out = run_source_captured(src, []).unwrap();
    assert_eq!(out, "SUM=15\nNE_OK\nLE_OK\nGE_OK\nLT_OK\n");
}

#[test]
fn loop_and_return_tables_route_the_last_site_and_the_done_case() {
    let src = "\
10 FOR I = 1 TO 2
20 GOSUB 100
30 NEXT I
40 FOR J = 3 TO 4
50 GOSUB 200
60 NEXT J
70 END
100 PRINT I
110 RETURN
200 PRINT J
210 RETURN
";
    assert_eq!(run_source_captured(src, []).unwrap(), "1\n2\n3\n4\n");
    let compiled = compile_program("tables.bas", src, &parse_program(src).unwrap()).unwrap();
    let tables = compiled
        .verified
        .functions()
        .flat_map(|f| f.instructions())
        .filter(|i| i.opcode == execution_tape::opcode::Opcode::BrTable)
        .count();
    assert_eq!(tables, 3);
}

#[test]
fn nested_gosub_and_return() {
    let src = "\
10 LET X = 2
20 GOSUB 100
30 PRINT X
40 END
100 LET X = X + 3
110 GOSUB 200
120 RETURN
200 LET X = X * 4
210 RETURN
";
    let out = run_source_captured(src, []).unwrap();
    assert_eq!(out, "20\n");
}

#[test]
fn input_multiple_variables() {
    let src = "\
10 INPUT A, B
20 PRINT A + B
30 END
";
    let out = run_source_captured(src, [17, 25]).unwrap();
    assert_eq!(out, "42\n");
}

#[test]
fn return_without_gosub_traps() {
    let src = "10 RETURN\n";
    let parsed = parse_program(src).unwrap();
    let compiled = compile_program("bad_ret.bas", src, &parsed).unwrap();
    let state = BasicHostState::new(std::io::empty(), Vec::<u8>::new());
    let err = run_compiled(&compiled, state, Default::default()).unwrap_err();
    assert!(matches!(err.trap, Trap::TrapCode(TRAP_BAD_RETURN)));
}

#[test]
fn rejects_undefined_literal_goto_at_compile_time() {
    let parsed = parse_program("10 GOTO 999\n").unwrap();
    let err = compile_program("bad.bas", "10 GOTO 999\n", &parsed)
        .err()
        .unwrap();
    assert!(err.message.contains("999"));

    let parsed2 = parse_program("10 GOSUB 888\n").unwrap();
    let err2 = compile_program("bad2.bas", "10 GOSUB 888\n", &parsed2)
        .err()
        .unwrap();
    assert!(err2.message.contains("888"));
}

#[test]
fn computed_goto_and_gosub_dispatch() {
    let src = "\
10 LET I = 1
20 GOSUB 100 * I
30 LET I = I + 1
40 IF I <= 3 THEN GOTO 20
50 LET T = 400
60 GOTO T + 10
100 PRINT 'SUB1'
110 RETURN
200 PRINT 'SUB2'
210 RETURN
300 PRINT 'SUB3'
310 RETURN
410 PRINT 'DONE'
420 END
";
    let out = run_source_captured(src, []).unwrap();
    assert_eq!(out, "SUB1\nSUB2\nSUB3\nDONE\n");
}

#[test]
fn computed_goto_to_missing_line_traps() {
    let src = "\
10 LET X = 999
20 GOTO X
";
    let parsed = parse_program(src).unwrap();
    let compiled = compile_program("bad_dyn.bas", src, &parsed).unwrap();
    let state = BasicHostState::new(std::io::empty(), Vec::<u8>::new());
    let err = run_compiled(&compiled, state, Default::default()).unwrap_err();
    assert!(matches!(err.trap, Trap::TrapCode(TRAP_BAD_TARGET)));
}

#[test]
fn duplicate_lines_overwrite_and_blank_line_deletes() {
    let src = "\
20 PRINT 2
10 PRINT 1
20 PRINT 20
10
";
    let out = run_source_captured(src, []).unwrap();
    assert_eq!(out, "20\n");
}

#[test]
fn fibonacci_example_runs_and_has_source_map() {
    let src = include_str!("../examples/fibonacci.bas");
    let parsed = parse_program(src).unwrap();
    let compiled = compile_program("fibonacci.bas", src, &parsed).unwrap();
    assert!(
        compiled
            .source_map
            .bind(compiled.verified.program())
            .is_ok()
    );
    let out = run_source_captured(src, []).unwrap();
    assert!(out.contains("FIBONACCI SEQUENCE"));
    assert!(out.contains("89"));
}

#[test]
fn grammar_parser_edge_cases_and_immediate_statements() {
    use tiny_basic::ast::{BinOp, ExprKind, PrintElem, Stmt};
    use tiny_basic::parser::{compiled_grammar, parse_statement};

    // Case-insensitive keywords & implicit LET shorthand
    let src = "10 a = 7\n20 print 'ok', a + 3\n30 rem ignore everything here\n40 end\n";
    let out = run_source_captured(src, []).unwrap();
    assert_eq!(out, "ok 10\n");

    // Immediate statement parsing (used by REPL)
    let stmt = parse_statement("  print 2 + 3 * 4  ").unwrap();
    match stmt {
        Stmt::Print { items, newline } => {
            assert!(newline);
            assert_eq!(items.len(), 1);
            match &items[0] {
                PrintElem::Expr(e) => {
                    assert!(matches!(e.kind, ExprKind::Binary { op: BinOp::Add, .. }));
                }
                _ => panic!("expected expr"),
            }
        }
        _ => panic!("expected print"),
    }

    // Multi-letter variables and unterminated strings are rejected
    assert!(parse_program("10 LET AB = 5\n").is_err());
    assert!(parse_program("10 PrInT 42\n").is_err());
    assert!(parse_program("10 PRINT \"unterminated\n").is_err());

    // Compiled grammar is inspectable and valid
    let g = compiled_grammar();
    assert!(g.effective_rule("statement").is_some());
    assert!(g.effective_rule("expr").is_some());
    assert!(!g.effective_rules().is_empty());
}

#[test]
fn palo_alto_for_next_step_and_nested_loops() {
    let src = "\
10 FOR I = 1 TO 3
20 FOR J = 10 TO 2 STEP -4
30 PRINT I; ':'; J; ' ';
40 NEXT J
50 PRINT
60 NEXT I
70 STOP
";
    let out = run_source_captured(src, []).unwrap();
    assert_eq!(out, "1:10 1:6 1:2 \n2:10 2:6 2:2 \n3:10 3:6 3:2 \n");
}

#[test]
fn palo_alto_array_at_abs_rnd_and_size() {
    let src = "\
10 FOR I = 0 TO 4
20 @(I) = (I - 2) * 10
30 NEXT I
40 FOR I = 0 TO 4
50 PRINT ABS(@(I)); ' ';
60 NEXT I
70 PRINT
80 R = RND(6)
90 IF R >= 1 IF R <= 6 PRINT 'RND_OK'
100 IF SIZE > 0 PRINT 'SIZE_OK'
";
    let out = run_source_captured(src, []).unwrap();
    assert_eq!(out, "20 10 0 10 20 \nRND_OK\nSIZE_OK\n");
}

#[test]
fn palo_alto_multi_stmt_abbreviations_print_width_and_if_forms() {
    let src = "\
10 A = 5; B = 12; P. #4, A; #4, B
20 IF A # B P. 'HASH_NE'
30 IF A P. 'TRUTHY'
40 IF A - 5 P. 'SHOULD_NOT_PRINT'
50 F. I = 1 TO 3; P. I;; N. I
60 P.
70 S.
80 P. 'UNREACHABLE'
";
    let out = run_source_captured(src, []).unwrap();
    assert_eq!(out, "   5  12\nHASH_NE\nTRUTHY\n123\n");
}

#[test]
fn palo_alto_input_prompt_and_array_target() {
    let src = "\
10 INPUT 'N=', @(3)
20 PRINT @(3) * 2
";
    let out = run_source_captured(src, [21]).unwrap();
    assert_eq!(out, "N=42\n");
}

#[test]
fn next_without_for_traps() {
    let src = "10 NEXT I\n";
    let parsed = parse_program(src).unwrap();
    let compiled = compile_program("bad_next.bas", src, &parsed).unwrap();
    let state = BasicHostState::new(std::io::empty(), Vec::<u8>::new());
    let err = run_compiled(&compiled, state, Default::default()).unwrap_err();
    assert!(matches!(err.trap, Trap::TrapCode(TRAP_BAD_NEXT)));
}

#[test]
fn real_patb_test_suite_passes() {
    let src = include_str!("../examples/patb/PATB-test.txt");
    let parsed = parse_program(src).unwrap();
    let compiled = compile_program("PATB-test.txt", src, &parsed).unwrap();
    assert!(
        compiled
            .source_map
            .bind(compiled.verified.program())
            .is_ok()
    );

    let out = run_source_captured(src, [1, 2, 3]).unwrap();
    assert!(out.contains("GOSUB & RETURN WORKED."), "output was:\n{out}");
    assert!(out.contains("LIFTOFF!"), "output was:\n{out}");
    assert!(out.contains("T+1, T+2, T+3, "), "output was:\n{out}");
    assert!(out.contains("T+10"), "output was:\n{out}");
    assert!(!out.contains("GOTO FAILED"), "output was:\n{out}");
    assert!(!out.contains("A>B"), "output was:\n{out}");
}

#[test]
fn real_patb_games_compile_and_run_scripted_sessions() {
    // 1. REVERSE.BAS (rules=0, reverse=0 to quit, try again=0)
    let rev_src = include_str!("../examples/patb/REVERSE.BAS");
    let rev_parsed = parse_program(rev_src).unwrap();
    let rev_compiled = compile_program("REVERSE.BAS", rev_src, &rev_parsed).unwrap();
    assert!(
        rev_compiled
            .source_map
            .bind(rev_compiled.verified.program())
            .is_ok()
    );
    let rev_out = run_source_captured(rev_src, [0, 0, 0]).unwrap();
    assert!(rev_out.contains("REVERSE -- A GAME OF SKILL"));
    assert!(rev_out.contains("O.K. HOPE YOU HAD FUN!!"));

    // 2. BATNUM.BAS (enter pile size = -1 to exit cleanly)
    let bat_src = include_str!("../examples/patb/BATNUM.BAS");
    let bat_parsed = parse_program(bat_src).unwrap();
    let bat_compiled = compile_program("BATNUM.BAS", bat_src, &bat_parsed).unwrap();
    assert!(
        bat_compiled
            .source_map
            .bind(bat_compiled.verified.program())
            .is_ok()
    );
    let bat_out = run_source_captured(bat_src, [-1]).unwrap();
    assert!(bat_out.contains("BATTLE OF NUMBERS"));

    // 3. TICTAC.BAS (choose X=1, then move 5, then move 0 to quit)
    let ttt_src = include_str!("../examples/patb/TICTAC.BAS");
    let ttt_parsed = parse_program(ttt_src).unwrap();
    let ttt_compiled = compile_program("TICTAC.BAS", ttt_src, &ttt_parsed).unwrap();
    assert!(
        ttt_compiled
            .source_map
            .bind(ttt_compiled.verified.program())
            .is_ok()
    );
    let ttt_out = run_source_captured(ttt_src, [1, 5, 0]).unwrap();
    assert!(ttt_out.contains("TIC-TAC-TOE"));
    assert!(ttt_out.contains("THE COMPUTER MOVES TO..."));
    assert!(ttt_out.contains("THANKS FOR THE GAME."));
}

#[test]
fn cli_and_repl_coverage() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let bin = env!("CARGO_BIN_EXE_tiny_basic");
    let help = Command::new(bin).arg("--help").output().unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("tiny_basic"));

    let bad = Command::new(bin).args(["a.bas", "b.bas"]).output().unwrap();
    assert!(!bad.status.success());

    let ex = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/fibonacci.bas");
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
    let repl_input = "\n0 BAD\n10 PRINT 6*7\n20 PRINT 1\n20\n10 BAD SYNTAX ???\nLIST\nDISASM\nRUN\nPRINT 100+23\nPRINT 1/0\n10 GOTO 999\nDISASM\nRUN\n10 PRINT 1/0\nRUN\nCLEAR\nBYE\n";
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
    assert!(text.contains("123"));
    assert!(text.contains("?COMPILE ERROR"));
    assert!(text.contains("?RUNTIME TRAP"));

    // EOF exit (no BYE)
    let eof = Command::new(bin).stdin(Stdio::null()).output().unwrap();
    assert!(eof.status.success());
}

#[test]
fn extra_basic_runtime_and_error_coverage() {
    use execution_tape::vm::Limits;
    use std::io::Cursor;
    use tiny_basic::compiler::compile_program;
    use tiny_basic::parser::parse_program;
    use tiny_basic::runtime::{BasicHostState, run_compiled};

    let src = "10 PRINT RND(100)\n20 END\n";
    let parsed = parse_program(src).unwrap();
    let compiled = compile_program("rng.bas", src, &parsed).unwrap();
    let state = BasicHostState::new(Cursor::new(Vec::<u8>::new()), Vec::<u8>::new())
        .with_rng_seed(0x1234_5678);
    let vm = run_compiled(&compiled, state, Limits::default()).unwrap();
    let out = String::from_utf8(vm.host().state().writer.clone()).unwrap();
    assert!(!out.trim().is_empty());

    // Runtime traps: division by zero & out-of-range array access
    for bad in ["10 PRINT 1/0\n", "10 LET @(-1)=5\n", "10 PRINT @(9999)\n"] {
        let p = parse_program(bad).unwrap();
        let c = compile_program("trap.bas", bad, &p).unwrap();
        let st = BasicHostState::new(Cursor::new(Vec::<u8>::new()), Vec::<u8>::new());
        assert!(run_compiled(&c, st, Limits::default()).is_err());
    }

    // Parse & compile error Display coverage
    assert!(!parse_program("10 ???").unwrap_err().to_string().is_empty());
    let bad_goto = parse_program("10 GOTO 999\n").unwrap();
    assert!(
        !compile_program("g.bas", "10 GOTO 999\n", &bad_goto)
            .err()
            .unwrap()
            .to_string()
            .is_empty()
    );
}

#[test]
fn unary_plus_and_negated_term_coverage() {
    use tiny_basic::runtime::run_source_captured;

    let src = "10 PRINT +42, -2*3, +3*4\n20 END\n";
    let out = run_source_captured(src, []).unwrap();
    assert!(
        out.contains("42") && out.contains("-6") && out.contains("12"),
        "out={out:?}"
    );
}

#[test]
fn malformed_basic_syntax_and_range_errors() {
    use tiny_basic::parser::{parse_program, parse_statement, parse_statements};

    for bad in [
        "0 PRINT 1\n",
        "40000 PRINT 1\n",
        "999999 PRINT 1\n",
        "10 PRINT 40000\n",
        "10 PRINT 999999999999999\n",
        "10 PRINT \"unclosed\n",
        "10 IF 1\n",
        "10 FOR X = 1\n",
        "10 PRINT (1 + 2\n",
        "NOTALINE\n",
    ] {
        let err = parse_program(bad).expect_err(&format!("expected parse error for {bad:?}"));
        assert!(!err.to_string().is_empty());
    }
    assert!(!parse_statement("???").unwrap_err().to_string().is_empty());
    assert!(
        !parse_statements("PRINT 1 +")
            .unwrap_err()
            .to_string()
            .is_empty()
    );
}

#[test]
fn input_retry_eof_and_edge_traps_coverage() {
    use execution_tape::vm::Limits;
    use std::io::Cursor;
    use tiny_basic::compiler::compile_program;
    use tiny_basic::parser::parse_program;
    use tiny_basic::runtime::{BasicHostState, run_compiled};

    let src = "10 INPUT A
20 PRINT A, RND(10)
30 END
";
    let parsed = parse_program(src).unwrap();
    let compiled = compile_program("in.bas", src, &parsed).unwrap();
    let state = BasicHostState::new(
        Cursor::new(
            b"oops
42
"
            .to_vec(),
        ),
        Vec::<u8>::new(),
    )
    .with_rng_seed(0);
    let vm = run_compiled(&compiled, state, Limits::default()).unwrap();
    let out = String::from_utf8(vm.host().state().writer.clone()).unwrap();
    assert!(out.contains("REDO FROM START"), "out={out:?}");
    assert!(out.contains("42"), "out={out:?}");

    // INPUT on EOF traps cleanly
    let eof_st = BasicHostState::new(Cursor::new(Vec::<u8>::new()), Vec::<u8>::new());
    assert!(run_compiled(&compiled, eof_st, Limits::default()).is_err());

    // RND(0) runtime trap
    let bad = "10 PRINT RND(0)
";
    let p = parse_program(bad).unwrap();
    let c = compile_program("rnd0.bas", bad, &p).unwrap();
    let st = BasicHostState::new(Cursor::new(Vec::<u8>::new()), Vec::<u8>::new());
    assert!(run_compiled(&c, st, Limits::default()).is_err());
}

#[test]
fn remaining_basic_edge_cases_coverage() {
    use tiny_basic::compiler::compile_program;
    use tiny_basic::parser::parse_program;
    use tiny_basic::runtime::run_source_captured;

    // Empty program hits `self.asm.jmp(self.end_label)`
    assert_eq!(run_source_captured("", []).unwrap(), "");

    // Negated parenthesized expression `-(A)` hits `unwrap_sole_number` returning None for non-number factor
    assert_eq!(
        run_source_captured("10 LET A=7\n20 PRINT -(A)\n", [])
            .unwrap()
            .trim(),
        "-7"
    );

    // GOSUB stack overflow (> 64 nested calls)
    assert!(run_source_captured("10 GOSUB 10\n", []).is_err());

    // Re-entering a FOR loop for the same variable pops the stale frame cleanly
    assert_eq!(
        run_source_captured(
            "10 FOR A=1 TO 5\n20 FOR A=1 TO 2\n30 PRINT A;\n40 NEXT A\n50 END\n",
            []
        )
        .unwrap(),
        "12"
    );

    // Immediate invalid statement in REPL
    use std::io::Write;
    use std::process::{Command, Stdio};
    let bin = env!("CARGO_BIN_EXE_tiny_basic");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"GOTO 999\nBYE\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("?ERROR:"));

    // RETURN with empty GOSUB stack when a GOSUB exists elsewhere in the program (hits host_pop_ret returning 0)
    assert!(
        run_source_captured(
            "10 RETURN
20 GOSUB 10
",
            []
        )
        .is_err()
    );

    // Two statements at same start span (empty/REM -> next) or normal empty compile
    let _ = compile_program("e.bas", "", &parse_program("").unwrap()).unwrap();
}

#[test]
fn tail_call_gosub_runs_in_constant_stack() {
    use tiny_basic::runtime::run_source_captured;

    // MAX_GOSUB_DEPTH is 64; 500 recursive calls succeed ONLY because tail GOSUBs
    // compile into direct jumps with zero return-stack growth!
    // Tests:
    //  - IF-guarded self-tail GOSUB falling through to RETURN on next line (lines 100..130)
    //  - Same-line `GOSUB ... : RETURN` (lines 200..220)
    //  - Mutual computed tail GOSUB ping-pong (lines 300..420)
    let src = "\
10 LET N=200: LET S=0
20 GOSUB 100
30 PRINT S
40 LET N=200: LET S=0
50 GOSUB 200
60 PRINT S
70 LET N=200: LET S=0
80 GOSUB 300
90 PRINT S
95 END
100 IF N=0 RETURN
110 LET S=S+N: LET N=N-1
120 GOSUB 100
130 RETURN
200 IF N=0 RETURN
210 LET S=S+N: LET N=N-1: GOSUB 200: RETURN
300 IF N=0 RETURN
310 LET S=S+1: LET N=N-1
320 GOSUB 400
330 REM COMMENT BEFORE RETURN STILL COUNTS AS TAIL
340 RETURN
400 IF N=0 RETURN
410 LET S=S+1: LET N=N-1
420 GOSUB 300+0: RETURN
";
    let out = run_source_captured(src, []).unwrap();
    // 200*201/2 = 20100
    assert_eq!(out, "20100\n20100\n200\n");
}
