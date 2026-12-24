use tiny_lisp::compiler::compile_program;
use tiny_lisp::parser::{compiled_grammar, parse_program};
use tiny_lisp::runtime::run_source_captured;

#[test]
fn seven_primitives_and_dotted_pairs() {
    let (_, v1) = run_source_captured("(CAR (CONS 'A '(B C)))").unwrap();
    assert_eq!(v1, "A");

    let (_, v2) = run_source_captured("(CDR (CONS 'A 'B))").unwrap();
    assert_eq!(v2, "B");

    let (_, v3) = run_source_captured("(CONS 'A 'B)").unwrap();
    assert_eq!(v3, "(A . B)");

    let (_, v4) =
        run_source_captured("(LIST (ATOM 'A) (ATOM '(A)) (EQ 'X 'X) (EQ 'X 'Y))").unwrap();
    assert_eq!(v4, "(T NIL T NIL)");
}

#[test]
fn lambda_closures_and_mccarthy_label_recursion() {
    // Immediate LAMBDA application + lexical closure
    let (_, v1) = run_source_captured("(((LAMBDA (X) (LAMBDA (Y) (PLUS X Y))) 10) 32)").unwrap();
    assert_eq!(v1, "42");

    // Classic McCarthy `(LABEL name (LAMBDA ...))` recursive factorial!
    let src = "\
((LABEL FACT (LAMBDA (N)
               (COND ((ZEROP N) 1)
                     (T (TIMES N (FACT (SUB1 N)))))))
 6)
";
    let (_, v2) = run_source_captured(src).unwrap();
    assert_eq!(v2, "720");
}

#[test]
fn lisp15_define_and_defun() {
    let src = "\
(DEFINE ((SQUARE (LAMBDA (X) (TIMES X X)))
         (SUMSQ  (LAMBDA (A B) (PLUS (SQUARE A) (SQUARE B))))))
(DEFUN FIB (N)
  (COND ((LESSP N 2) N)
        (T (PLUS (FIB (SUB1 N)) (FIB (DIFFERENCE N 2))))))
(LIST (SUMSQ 3 4) (FIB 10))
";
    let (_, v) = run_source_captured(src).unwrap();
    assert_eq!(v, "(25 55)");
}

#[test]
fn mccarthy_1960_metacircular_eval_and_source_map() {
    let src = include_str!("../examples/metacircular.lisp");
    let exprs = parse_program(src).unwrap();
    let (compiled, _) = compile_program("metacircular.lisp", src, &exprs).unwrap();
    assert!(
        compiled
            .source_map
            .bind(compiled.verified.program())
            .is_ok()
    );

    let (out, last) = run_source_captured(src).unwrap();
    assert_eq!(out, "(A M (A M C) D)\n");
    assert_eq!(last, "(A M (A M C) D)");

    assert!(!compiled_grammar().effective_rules().is_empty());
}

#[test]
fn lisp15_1962_wang_propositional_theorem_prover() {
    let src = include_str!("../examples/wang_prover.lisp");
    let exprs = parse_program(src).unwrap();
    let (compiled, _) = compile_program("wang_prover.lisp", src, &exprs).unwrap();
    assert!(
        compiled
            .source_map
            .bind(compiled.verified.program())
            .is_ok()
    );

    let (out, last) = run_source_captured(src).unwrap();
    assert_eq!(out, "T\nT\nNIL\nT\nT\n");
    assert_eq!(last, "T");
}

#[test]
fn mccarthy_1960_symbolic_differentiation() {
    let src = include_str!("../examples/diff.lisp");
    let exprs = parse_program(src).unwrap();
    let (compiled, _) = compile_program("diff.lisp", src, &exprs).unwrap();
    assert!(
        compiled
            .source_map
            .bind(compiled.verified.program())
            .is_ok()
    );

    let (out, last) = run_source_captured(src).unwrap();
    assert_eq!(out, "(PLUS (PLUS X X) 3)\n(A B C)\n6\n");
    assert_eq!(last, "6");
}

#[test]
fn mccarthy_1960_classics_ff_subst_flatten_quicksort() {
    let src = include_str!("../examples/classic_1960.lisp");
    let exprs = parse_program(src).unwrap();
    let (compiled, _) = compile_program("classic_1960.lisp", src, &exprs).unwrap();
    assert!(
        compiled
            .source_map
            .bind(compiled.verified.program())
            .is_ok()
    );

    let (out, last) = run_source_captured(src).unwrap();
    assert_eq!(
        out,
        "A\n(A ((X . Y) C) (X . Y))\n(1 2 3 4 5)\n(1 2 3 4 5 6 7 8 9)\n"
    );
    assert_eq!(last, "(1 2 3 4 5 6 7 8 9)");
}

#[test]
fn cli_and_repl_coverage() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let bin = env!("CARGO_BIN_EXE_tiny_lisp");
    let help = Command::new(bin).arg("--help").output().unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("tiny_lisp"));

    let bad = Command::new(bin)
        .args(["a.lisp", "b.lisp"])
        .output()
        .unwrap();
    assert!(!bad.status.success());

    let ex = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/metacircular.lisp");
    let dis = Command::new(bin).args(["--disasm", ex]).output().unwrap();
    assert!(dis.status.success());

    let run = Command::new(bin).arg(ex).output().unwrap();
    assert!(run.status.success());

    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let repl_input = "\n(DEFUN SQ (X) (* X X))\n(SQ 7)\n(BAD\n(DEFINE)\n(UNKNOWN_FN 1)\nBYE\n";
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(repl_input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("49"));

    // EOF exit (no BYE)
    let eof = Command::new(bin).stdin(Stdio::null()).output().unwrap();
    assert!(eof.status.success());
}

#[test]
fn extra_lisp15_primitives_and_ast_display() {
    use tiny_lisp::compiler::compile_program;
    use tiny_lisp::parser::parse_program;
    use tiny_lisp::runtime::run_source_captured;

    // Exercise ast::SExpr Display (Nil, Symbol, Int, proper list, dotted pair)
    let exprs = parse_program("NIL FOO 42 (A B C) (A . B)").unwrap();
    let shown: Vec<String> = exprs.iter().map(ToString::to_string).collect();
    assert_eq!(shown, vec!["NIL", "FOO", "42", "(A B C)", "(A . B)"]);

    // Exercise SETQ, EQUAL, NUMBERP, REVERSE, LENGTH, QUOTIENT, REMAINDER, ZEROP,
    // GREATERP, ADD1, CDAR, CDDR, TERPRI, AND higher-order invocation of primitives via APPLY/funcall!
    let src = r#"
(SETQ GX 100)
(DEFUN CALL1 (F X) (F X))
(DEFUN CALL2 (F X Y) (F X Y))
(PRINT (LIST
  GX
  (EQUAL (QUOTE (1 (2 3))) (QUOTE (1 (2 3))))
  (EQUAL (QUOTE (1 2)) (QUOTE (1 3)))
  (NUMBERP 42)
  (NUMBERP (QUOTE A))
  (REVERSE (QUOTE (1 2 3)))
  (LENGTH (QUOTE (A B C D)))
  (QUOTIENT 23 5)
  (REMAINDER 23 5)
  (ZEROP 0)
  (ZEROP 3)
  (GREATERP 9 4)
  (ADD1 41)
  (CDAR (QUOTE ((1 2 3) 4)))
  (CDDR (QUOTE (1 2 3 4)))
  (CAR NIL)
  (CDR NIL)
  (CALL1 CAR (QUOTE (10 20)))
  (CALL1 CDR (QUOTE (10 20)))
  (CALL2 CONS 1 2)
  (CALL1 ATOM 7)
  (CALL2 EQ 7 7)
  (CALL1 NULL NIL)
  (CALL2 EQUAL (QUOTE (A)) (QUOTE (A)))
  (CALL1 NUMBERP 9)
  (CALL1 PRINT 99)
  (CALL1 (LAMBDA (X) X) (QUOTE OK))
))
(TERPRI)
(PRINT CAR)
(PRINT (LAMBDA (X) X))
(TERPRI)
(QUOTE DONE)
"#;
    let (printed, val) = run_source_captured(src).unwrap();
    assert_eq!(val, "DONE");
    assert!(printed.contains("100"));
    assert!(printed.contains("(3 2 1)"));
    assert!(printed.contains("#<PRIM:"));
    assert!(printed.contains("#<LAMBDA:"));

    // Compile/parse error Display coverage
    for bad in [
        "(SETQ 1 2)",
        "(SETQ X)",
        "(DEFUN 1 (X) X)",
        "(LAMBDA 1 2)",
        "(QUOTE)",
        "(LABEL 1 2)",
    ] {
        let e = parse_program(bad).unwrap();
        let err = compile_program("bad.lisp", bad, &e).err().unwrap();
        assert!(!err.to_string().is_empty());
    }
    assert!(!parse_program("(").unwrap_err().to_string().is_empty());
}

#[test]
fn malformed_lisp_syntax_and_overflow_errors() {
    use tiny_lisp::parser::parse_program;

    for bad in [
        "9999999999999999999999999999999",
        "(A B",
        ")",
        "(A . )",
        "(A . B C)",
        "'",
    ] {
        let err = parse_program(bad).expect_err(&format!("expected parse error for {bad:?}"));
        assert!(!err.to_string().is_empty());
    }
}

#[test]
fn compiler_validation_errors_and_progn_coverage() {
    use tiny_lisp::compiler::compile_program;
    use tiny_lisp::parser::parse_program;
    use tiny_lisp::runtime::run_source_captured;

    // Exercise PROGN (empty and multi-expression)
    let (_, v1) = run_source_captured("(PROGN)").unwrap();
    assert_eq!(v1, "NIL");
    let (_, v2) = run_source_captured("(PROGN 1 2 3)").unwrap();
    assert_eq!(v2, "3");

    for bad in [
        "(1 . 2)",
        "(LABEL F)",
        "(LABEL F 123)",
        "(LABEL F (NOTLAMBDA (X) X))",
        "(DEFUN F (X))",
        "(DEFINE)",
        "(DEFINE 123)",
        "(DEFINE (123))",
        "(DEFINE ((F)))",
        "(DEFINE ((123 (LAMBDA (X) X))))",
        "(COND 123)",
        "(COND (T))",
        "(LAMBDA (X))",
        "(LAMBDA (123) 1)",
    ] {
        let exprs = parse_program(bad).unwrap_or_else(|e| panic!("failed to parse {bad:?}: {e}"));
        let err = compile_program("bad.lisp", bad, &exprs)
            .err()
            .unwrap_or_else(|| panic!("expected compile error for {bad:?}"));
        assert!(!err.to_string().is_empty());
    }
}

#[test]
fn runtime_traps_and_first_class_terpri_coverage() {
    use tiny_lisp::runtime::run_source_captured;

    // First-class PRIM_TERPRI via higher-order call
    let (printed, _) =
        run_source_captured("(DEFUN CALL0 (F) (F)) (CALL0 TERPRI) (QUOTE OK)").unwrap();
    assert_eq!(printed, "\n");

    for trap_src in [
        "(QUOTIENT 10 0)",
        "(QUOTIENT 10)",
        "(REMAINDER 10 0)",
        "(REMAINDER 10)",
        "(GREATERP 1)",
        "(MEMBER 1)",
        "(CAR 42)",
        "(CDR 42)",
        "(+ 1 (QUOTE A))",
        "(REVERSE (QUOTE (1 . 2)))",
        "(DEFUN CALL1 (F X) (F X)) (CALL1 ATOM 1 2)",
        "(DEFUN CALL1 (F X) (F X)) (CALL1 NUMBERP 1 2)",
        "(DEFUN F (X) X) (F 1 2)",
        "(42 1)",
        "UNBOUND_SYM_XYZ",
    ] {
        assert!(
            run_source_captured(trap_src).is_err(),
            "expected runtime trap for {trap_src:?}"
        );
    }
}

#[test]
fn remaining_lisp_edge_cases_and_prim_traps() {
    use tiny_lisp::runtime::run_source_captured;

    // Valid edge cases: unary `(- 5)` and false branches of ATOM, NUMBERP, GREATERP via first-class prims
    let (_, val) = run_source_captured(
        r#"
(DEFUN C1 (F X) (F X))
(DEFUN C2 (F X Y) (F X Y))
(LIST (- 5) (C1 ATOM (QUOTE (1 2))) (C1 NUMBERP (QUOTE A)) (C2 GREATERP 2 5))
"#,
    )
    .unwrap();
    assert_eq!(val, "(-5 NIL NIL NIL)");

    for trap_src in [
        "(DEFUN C0 (F) (F)) (C0 CAR)",
        "(DEFUN C0 (F) (F)) (C0 ATOM)",
        "(DEFUN C0 (F) (F)) (C0 NUMBERP)",
        "(DEFUN C0 (F) (F)) (C0 CDR)",
        "(DEFUN C0 (F) (F)) (C0 CAAR)",
        "(DEFUN C0 (F) (F)) (C0 CADR)",
        "(DEFUN C0 (F) (F)) (C0 CDAR)",
        "(DEFUN C0 (F) (F)) (C0 CDDR)",
        "(DEFUN C0 (F) (F)) (C0 CADDR)",
        "(DEFUN C0 (F) (F)) (C0 CADAR)",
        "(DEFUN C0 (F) (F)) (C0 CADDAR)",
        "(DEFUN C0 (F) (F)) (C0 CONS)",
        "(DEFUN C0 (F) (F)) (C0 EQ)",
        "(DEFUN C0 (F) (F)) (C0 NULL)",
        "(DEFUN C0 (F) (F)) (C0 EQUAL)",
        "(DEFUN C0 (F) (F)) (C0 APPEND)",
        "(DEFUN C0 (F) (F)) (C0 REVERSE)",
        "(DEFUN C0 (F) (F)) (C0 LENGTH)",
        "(DEFUN C0 (F) (F)) (C0 ZEROP)",
        "(DEFUN C0 (F) (F)) (C0 LESSP)",
        "(DEFUN C0 (F) (F)) (C0 ADD1)",
        "(DEFUN C0 (F) (F)) (C0 SUB1)",
        "(DEFUN C0 (F) (F)) (C0 PRINT)",
        "(DEFUN C0 (F) (F)) (C0 -)",
        "(MEMBER 9 (QUOTE (1 . 2)))",
    ] {
        assert!(
            run_source_captured(trap_src).is_err(),
            "expected runtime trap for Lisp {trap_src:?}"
        );
    }
}

#[test]
fn apply_dispatches_all_lambda_ids_through_one_table() {
    use execution_tape::opcode::Opcode;
    let src = "(LAMBDA (X) X)\n".repeat(64);
    let (compiled, _) =
        compile_program("dispatch.lisp", &src, &parse_program(&src).unwrap()).unwrap();
    let apply = compiled
        .verified
        .functions()
        .find(|f| compiled.verified.program().function_name(f.id()) == Some("lisp_apply"))
        .unwrap();
    let count = |op| apply.instructions().filter(|i| i.opcode == op).count();
    assert_eq!(count(Opcode::BrTable), 1);
    assert_eq!(count(Opcode::TailCall), 64);
    assert_eq!(count(Opcode::Call), 0);
}

#[test]
fn proper_tail_calls_via_apply() {
    use tiny_lisp::runtime::run_source_captured;

    // 5,000-deep self-tail recursion + mutual tail recursion + tail AND/OR/PROGN/COND
    // all run in O(1) execution_tape VM call-stack depth through native tail calls.
    let src = r#"
(DEFUN SUM-TAIL (N ACC)
  (COND ((ZEROP N) ACC)
        (T (SUM-TAIL (SUB1 N) (+ ACC N)))))

(DEFUN MY-EVENP (N)
  (COND ((ZEROP N) T)
        (T (MY-ODDP (SUB1 N)))))

(DEFUN MY-ODDP (N)
  (COND ((ZEROP N) NIL)
        (T (MY-EVENP (SUB1 N)))))

(DEFUN TAIL-FORMS (X)
  (PROGN
    (AND)
    (OR)
    (PROGN)
    (AND T (OR NIL (COND ((EQ X 1) (SUM-TAIL 10 0))
                         ((EQ X 2) (AND NIL 99))
                         ((EQ X 3) (OR 77 99)))))))

(LIST
  (SUM-TAIL 5000 0)
  (MY-EVENP 4000)
  (MY-ODDP 4001)
  (TAIL-FORMS 1)
  (TAIL-FORMS 2)
  (TAIL-FORMS 3)
  (TAIL-FORMS 4))
"#;
    let (_, val) = run_source_captured(src).unwrap();
    // 5000 * 5001 / 2 = 12502500
    assert_eq!(val, "(12502500 T T 55 NIL 77 NIL)");

    // Tail-position compile error checks (improper list, bad COND clause in tail position)
    use tiny_lisp::compiler::compile_program;
    use tiny_lisp::parser::parse_program;
    for bad in [
        "(LAMBDA (X) (1 . 2))",
        "(LAMBDA (X) (COND 123))",
        "(LAMBDA (X) (COND (T)))",
    ] {
        let e = parse_program(bad).unwrap();
        assert!(compile_program("bad.lisp", bad, &e).is_err());
    }
}
