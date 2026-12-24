use tiny_scheme::compiler::compile_program;
use tiny_scheme::parser::{compiled_grammar, parse_program};
use tiny_scheme::runtime::run_source_captured;

#[test]
fn lisp1_first_class_closures_and_set_bang() {
    let src = "\
(define (make-adder x)
  (lambda (y) (+ x y)))
(define add10 (make-adder 10))
(define (make-counter)
  (let ((n 0))
    (lambda () (set! n (+ n 1)) n)))
(define c (make-counter))
(list ((if #t + -) 3 4)
      (add10 32)
      (c) (c) (c))
";
    let (_, val) = run_source_captured(src).unwrap();
    assert_eq!(val, "(7 42 1 2 3)");
}

#[test]
fn scheme_apply_has_one_indirect_tail_call_for_any_number_of_lambdas() {
    use execution_tape::opcode::Opcode;

    fn dispatch_size(source: &str) -> usize {
        let datums = parse_program(source).unwrap();
        let (compiled, _) = compile_program("dispatch.scm", source, &datums).unwrap();
        let apply = compiled
            .verified
            .functions()
            .find(|f| compiled.verified.program().function_name(f.id()) == Some("scheme_apply"))
            .unwrap();
        assert_eq!(
            apply
                .instructions()
                .filter(|i| i.opcode == Opcode::TailCallIndirect)
                .count(),
            1
        );
        apply.instructions().len()
    }

    let small = "(lambda (x) x)\n";
    let large = small.repeat(128);
    assert_eq!(dispatch_size(small), dispatch_size(&large));
}

#[test]
fn proper_tail_calls_via_named_let_and_letrec() {
    // Mutual recursion must replace frames even when the closure changes.
    let src = "\
(define (sum-to n)
  (let loop ((i 0) (acc 0))
    (if (> i n) acc (loop (+ i 1) (+ acc i)))))
(define parity
  (letrec ((even? (lambda (n) (if (= n 0) #t (odd? (- n 1)))))
           (odd?  (lambda (n) (if (= n 0) #f (even? (- n 1))))))
    (list (even? 200) (odd? 200) (odd? 201))))
(cons (sum-to 2000) parity)
";
    let (_, val) = run_source_captured(src).unwrap();
    assert_eq!(val, "(2001000 #t #f #t)");
}

#[test]
fn variadic_lambda_apply_quasiquote_vectors_and_strings() {
    let src = "\
(define (sum-all first . rest)
  (apply + first rest))
(define xs '(2 3 4))
(define v #(10 20 30))
(vector-set! v 1 99)
(list (sum-all 1 2 3 4 5)
      `(1 ,@xs 5)
      (vector->list v)
      (string-append \"hello\" \" \" \"r7rs\")
      (cond ((zero? 1) 'no)
            ((even? 4) 'yes)
            (else 'other)))
";
    let (_, val) = run_source_captured(src).unwrap();
    assert_eq!(val, "(15 (1 2 3 4 5) (10 99 30) \"hello r7rs\" yes)");
}

#[test]
fn truthiness_only_false_is_falsy_and_let_star() {
    let src = "\
(let* ((a 10)
       (b (* a 2))
       (c (if '() 'nil-is-true 'bad))
       (d (if 0 'zero-is-true 'bad))
       (e (if #f 'bad 'false-is-false)))
  (list a b c d e))
";
    let (_, val) = run_source_captured(src).unwrap();
    assert_eq!(val, "(10 20 nil-is-true zero-is-true false-is-false)");
}

#[test]
fn sicp_demo_runs_and_source_map_binds() {
    let src = include_str!("../examples/sicp_demo.scm");
    let datums = parse_program(src).unwrap();
    let (compiled, _) = compile_program("sicp_demo.scm", src, &datums).unwrap();
    assert!(
        compiled
            .source_map
            .bind(compiled.verified.program())
            .is_ok()
    );

    let (out, _) = run_source_captured(src).unwrap();
    assert_eq!(
        out,
        "Squares: (1 4 9 16 25)\nCounter: 15 22\nSum 1..500: 125250\n"
    );
    assert!(!compiled_grammar().effective_rules().is_empty());
}

#[test]
fn cli_and_repl_coverage() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let bin = env!("CARGO_BIN_EXE_tiny_scheme");
    let help = Command::new(bin).arg("--help").output().unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("tiny_scheme"));

    let bad = Command::new(bin).args(["a.scm", "b.scm"]).output().unwrap();
    assert!(!bad.status.success());

    let ex = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/sicp_demo.scm");
    let dis = Command::new(bin).args(["--disasm", ex]).output().unwrap();
    assert!(dis.status.success());

    let run = Command::new(bin).arg(ex).output().unwrap();
    assert!(run.status.success());

    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let repl_input = "\n(define (sq x) (* x x))\n(sq 9)\n(bad\n(define)\n(/ 1 0)\n(exit)\n";
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(repl_input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("81"));

    // CLI file returning a non-void value (hits `println!("=> ...")`)
    let tmp_scm = std::env::temp_dir().join("tiny_scheme_val_test.scm");
    std::fs::write(
        &tmp_scm,
        "(+ 20 22)
",
    )
    .unwrap();
    let val_run = Command::new(bin).arg(&tmp_scm).output().unwrap();
    let _ = std::fs::remove_file(&tmp_scm);
    assert!(val_run.status.success());
    assert!(String::from_utf8_lossy(&val_run.stdout).contains("=> 42"));

    // EOF exit (no (exit))
    let eof = Command::new(bin).stdin(Stdio::null()).output().unwrap();
    assert!(eof.status.success());
}

#[test]
fn extra_r7rs_features_and_floats_coverage() {
    use tiny_scheme::compiler::compile_program;
    use tiny_scheme::parser::parse_program;
    use tiny_scheme::runtime::run_source_captured;

    let src = r#"
(define out '())
(when #t (set! out (cons 1 out)))
(when #f (set! out (cons 99 out)))
(unless #f (set! out (cons 2 out)))
(unless #t (set! out (cons 98 out)))
(if #f (set! out (cons 97 out)))
(if #t (set! out (cons 3 out)))

; Float arithmetic, division, quotient/remainder, comparisons, math
(define f1 (+ 1.5 2.5))
(define f2 (- 5.5 1.25))
(define f3 (- 2.5))
(define f4 (* 2.0 3.5))
(define f5 (/ 7 2))
(define f6 (/ 9.0 3.0))
(define f7 (abs -3.5))
(define q1 (quotient 17 5))
(define r1 (remainder 17 5))
(define ge1 (>= 5 5))
(define ge2 (>= 4 5))
(define fl1 (floor 3.7))
(define ce1 (ceiling 3.2))
(define tr1 (truncate -3.7))
(define rd1 (round 3.5))
(define in1 (inexact 7))
(define ex1 (exact 7.0))
(define sq1 (sqrt 2.0))
(define pw1 (expt 2.0 3.0))
(define in2 (inexact 3.5))
(define ex2 (exact 7))

; Strings & pairs & cxr
(define st1 (string? "abc"))
(define st2 (string? 42))
(define sl1 (string-length "hello"))
(define sc1 (string-copy "abcdef"))
(define sc2 (string-copy "abcdef" 2))
(define sb1 (substring "abcdef" 1 4))
(define pair (cons 10 20))
(set-car! pair 11)
(set-cdr! pair 22)
(define nested '((1 2) 3 4))
(define c1 (caar nested))
(define c2 (cdar nested))
(define c3 (caddr nested))

; Display / write formatting of procedures, apply, vectors, floats, nil
(display '())
(display f5)
(display #(1 2 3))
(display +)
(display apply)
(display (lambda (x) x))
(newline)

(list out f1 f2 f3 f4 f5 f6 f7 q1 r1 ge1 ge2 fl1 ce1 tr1 rd1 in1 ex1 in2 ex2
      (> sq1 1.4) pw1 st1 st2 sl1 sc1 sc2 sb1 pair c1 c2 c3)
"#;
    let (printed, val) = run_source_captured(src).unwrap();
    assert!(printed.contains("()"));
    assert!(printed.contains("7/2"));
    assert!(printed.contains("#(1 2 3)"));
    assert!(printed.contains("#<primitive:"));
    assert!(printed.contains("#<primitive:apply>"));
    assert!(printed.contains("#<procedure:"));
    assert!(val.contains("(3 2 1)"));
    assert!(val.contains("\"bcd\""));
    assert!(val.contains("(11 . 22)"));

    // Compile/parse error Display coverage
    for bad in [
        "(when #t)",
        "(unless #t)",
        "(if #t)",
        "(set! 1 2)",
        "(lambda 1 2)",
        "(define)",
    ] {
        let d = parse_program(bad).unwrap();
        let err = compile_program("bad.scm", bad, &d).err().unwrap();
        assert!(!err.to_string().is_empty());
    }
    let pe = parse_program("(").unwrap_err();
    assert!(!pe.to_string().is_empty());
}

#[test]
fn string_escape_sequences_coverage() {
    use tiny_scheme::runtime::run_source_captured;

    let src = r#"(define s "a\nb\rc\td\"e\\f\zg") (display s) (string-length s)"#;
    let (printed, val) = run_source_captured(src).unwrap();
    assert_eq!(printed, "a\nb\rc\td\"e\\fzg");
    assert_eq!(val, "13");
}

#[test]
fn malformed_scheme_syntax_and_overflow_errors() {
    use tiny_scheme::parser::parse_program;

    for bad in [
        "#z123",
        "\"unclosed string",
        "(1 2",
        "#(1 2",
        ")",
        "(1 . )",
        "(1 . 2 3)",
        "#z",
        "'",
    ] {
        let err = parse_program(bad).expect_err(&format!("expected parse error for {bad:?}"));
        assert!(!err.to_string().is_empty());
    }
}

#[test]
fn compiler_validation_errors_coverage() {
    use tiny_scheme::compiler::compile_program;
    use tiny_scheme::parser::parse_program;

    for bad in [
        "(lambda (1) 2)",
        "(lambda (x . 1) 2)",
        "(lambda (x))",
        "(define (f x))",
        "(cond (else))",
        "(1 . 2)",
        "(quote)",
        "(quote 1 2)",
        "(quasiquote)",
        "(quasiquote 1 2)",
        "(cond 1)",
        "(cond ())",
        "(case 1)",
        "(case 1 2)",
        "(case 1 ((1)))",
        "(lambda)",
        "(define x)",
        "(define x 1 2)",
        "(define (1 x) x)",
        "(define 42 1)",
        "(set! x)",
        "(set! x 1 2)",
        "(let)",
        "(let loop ((x 1)))",
        "(let*)",
        "(letrec)",
        "(let (1) 2)",
        "(let ((x)) 2)",
        "(let ((1 2)) 3)",
        "(let ((x 1) . 2) 3)",
        "(let loop 1 2)",
    ] {
        let datums = parse_program(bad).unwrap_or_else(|e| panic!("failed to parse {bad:?}: {e}"));
        let err = compile_program("bad.scm", bad, &datums)
            .err()
            .unwrap_or_else(|| panic!("expected compile error for {bad:?}"));
        assert!(!err.to_string().is_empty());
    }
}

#[test]
fn runtime_edge_cases_and_traps_coverage() {
    use tiny_scheme::runtime::run_source_captured;

    // Valid edge cases: unary `/`, exact int `/`, float `string->number`, mixed int-float `-`
    let (_, val) = run_source_captured(
        r#"(list (/ 4) (/ 2.0) (/ 12 3) (- 10 2.5) (string->number "3.5") (string->number "nope"))"#,
    )
    .unwrap();
    assert_eq!(val, "(1/4 0.5 4 7.5 3.5 #f)");

    // Runtime type, arity, and bounds traps across core primitives
    for trap_src in [
        "(/ 1 0)",
        "(/ 0)",
        "(quotient 1 0)",
        "(quotient 1)",
        "(remainder 1 0)",
        "(remainder 1)",
        "(car 42)",
        "(car)",
        "(cdr 42)",
        "(set-car! 42 1)",
        "(set-car! 42)",
        "(set-cdr! 42 1)",
        "(vector-ref #(1 2) 5)",
        "(vector-ref 42 0)",
        "(vector-ref #(1))",
        "(vector-set! #(1 2) 5 0)",
        "(vector-set! 42 0 1)",
        "(vector-set! #(1) 0)",
        "(vector->list 42)",
        "(vector->list)",
        "(list->vector 42)",
        "(string-length 42)",
        "(string-length)",
        "(string->number 42)",
        "(string->number)",
        "(substring 42 0 1)",
        "(substring \"abc\" 2 1)",
        "(substring \"abc\" 0 9)",
        "(substring)",
        "(string=? 42 \"a\")",
        "(string=? \"a\")",
        "(boolean=? 1 #t)",
        "(boolean=? #t)",
        "(symbol=? 1 'a)",
        "(symbol=? 'a)",
        "(member 1)",
        "(list-set! '(1 2) 5 9)",
        "(list-set! '(1 2) 0)",
        "(vector-copy 42)",
        "(vector-copy #(1 2) 5)",
        "(vector-copy! 42 0 #(1))",
        "(vector-copy! #(1) 0 #(1 2))",
        "(vector-fill! 42 0)",
        "(vector-fill! #(1 2) 0 5)",
        "(set! nonexistent 1)",
        "nonexistent",
        "((lambda (x) x) 1 2)",
        "(42 1)",
    ] {
        assert!(
            run_source_captured(trap_src).is_err(),
            "expected runtime trap for {trap_src:?}"
        );
    }
}

#[test]
fn remaining_scheme_edge_cases_and_prim_traps() {
    use tiny_scheme::runtime::run_source_captured;

    // Valid edge cases: 1-element cond clause, empty begin, bare (), mixed float+int,
    // string-ci=?, unequal string=?, integer floor/round, non-square int sqrt, lcm with 0,
    // empty append, assoc miss on empty/non-matching alist
    let (_, val) = run_source_captured(
        r#"
(begin)
(list
  (cond (42))
  ()
  (+ 1.5 2)
  (- 5.5 2)
  (* 2.5 4)
  (append)
  (string-ci=? "AbC" "abc")
  (string-ci=? "AbC" "xyz")
  (string=? "a" "b")
  (floor 5)
  (ceiling 5)
  (truncate 5)
  (round 5)
  (> (sqrt 2) 1.4)
  (lcm 0 5)
  (assoc 'z '((a 1) (b 2)))
  (member 'z '(a b))
  (list? '(1 2 . 3)))
"#,
    )
    .unwrap();
    assert!(
        val.contains("(42 () 3.5 3.5 10.0 () #t #f #f 5 5 5 5 #t 0 #f #f #f)"),
        "val={val}"
    );

    // Remaining arity, type, and bounds traps across primitives
    for trap_src in [
        "(apply +)",
        "((lambda (x y . rest) x) 1)",
        "(+ 1 \"a\")",
        "(quotient 1.5 2)",
        "(modulo 1)",
        "(modulo 1 0)",
        "(< 1)",
        "(zero?)",
        "(positive?)",
        "(negative?)",
        "(odd?)",
        "(even?)",
        "(abs)",
        "(not)",
        "(boolean?)",
        "(null?)",
        "(pair?)",
        "(list?)",
        "(symbol?)",
        "(number?)",
        "(integer?)",
        "(real?)",
        "(string?)",
        "(vector?)",
        "(procedure?)",
        "(eq? 1)",
        "(eqv? 1)",
        "(equal? 1)",
        "(cons 1)",
        "(cdr)",
        "(set-cdr! 1)",
        "(caar)",
        "(cadr)",
        "(cdar)",
        "(cddr)",
        "(caddr)",
        "(length)",
        "(reverse)",
        "(list-ref '(1))",
        "(list-ref '(1) -1)",
        "(list-ref '(1) 5)",
        "(list-tail '(1))",
        "(list-tail '(1) -1)",
        "(assoc 1)",
        "(member 9 '(1 . 2))",
        "(make-vector -1)",
        "(vector-length)",
        "(vector-length 1)",
        "(vector->list #(1 2) 3)",
        "(list->vector)",
        "(string-append 1)",
        "(number->string)",
        "(symbol->string)",
        "(symbol->string 1)",
        "(string->symbol)",
        "(string->symbol 1)",
        "(display)",
        "(write)",
        "(boolean=? #t 1)",
        "(symbol=? 'a 1)",
        "(string=? \"a\" 1)",
        "(memq 1)",
        "(memq 9 '(1 . 2))",
        "(assq 1)",
        "(make-list -1)",
        "(list-set! '(1 2) -1 9)",
        "(list-set! '(1 . 2) 1 9)",
        "(list-copy)",
        "(exact?)",
        "(inexact?)",
        "(exact)",
        "(inexact)",
        "(floor)",
        "(sqrt)",
        "(expt 2)",
        "(vector-copy)",
        "(vector-copy! #(1) 0)",
        "(vector-copy! #(1) 0 42)",
        "(vector-copy! #(1 2) 0 #(3) 5)",
        "(vector-fill! #(1))",
        "(vector-append 42)",
        "(string-copy)",
    ] {
        assert!(
            run_source_captured(trap_src).is_err(),
            "expected runtime trap for Scheme {trap_src:?}"
        );
    }
}

#[test]
fn tail_calls_through_and_and_or() {
    // R7RS 3.5 requires the last expression of `and` and `or` to be in tail context
    // (as used by `all?` in R7RS 6.14 when walking >64 environment variables on CI!).
    let src = r#"
(define (all? pred ls)
  (or (null? ls) (and (pred (car ls)) (all? pred (cdr ls)))))
(define (make-n n acc)
  (if (= n 0) acc (make-n (- n 1) (cons n acc))))
(list
  (all? number? (make-n 500 '()))
  (all? number? (append (make-n 200 '()) '("nope")))
  ((lambda () (and)))
  ((lambda () (or))))
"#;
    let (_, val) = run_source_captured(src).unwrap();
    assert_eq!(val, "(#t #f #t #f)");
}

#[test]
fn macros_and_compiler_error_paths_coverage() {
    // Exercise valid macro edge cases: vector patterns & templates, nested `,@` in quasiquote,
    // `define-syntax` in expression position, improper list templates, `free-identifier=?` with
    // core bindings, `case =>`, `guard` clauses (`=>`, 1-elem, `else`), `let-values` parallel &
    // variadic `define-values`, `define-record-type` with defaulted field, `do` without step!
    let ok_src = r#"
(define-syntax vec-mac
  (syntax-rules ()
    ((_ #(a b ...)) (vector a b ...))))
(define-syntax dotted-mac
  (syntax-rules ()
    ((_ (a . b)) (cons a 'b))))
(define-syntax match-core
  (syntax-rules (if)
    ((_ if) 'got-if)
    ((_ x) 'other)))
(define-syntax nested-qq-mac
  (syntax-rules ()
    ((_ x) `(a `(b ,@,x) . ,x))))
(define-values (dv1 . dv-rest) (values 10 20 30))
(define-record-type <box2>
  (make-box2 a)
  box2?
  (a box2-a)
  (b box2-b set-box2-b!))
(let ((bx (make-box2 7)))
  (set-box2-b! bx 9)
  (list
    (vec-mac #(1 2 3))
    (dotted-mac (1 . 2))
    (match-core if)
    (match-core 5)
    (nested-qq-mac '(1 2))
    dv1
    dv-rest
    (box2? bx)
    (box2-a bx)
    (box2-b bx)
    (let-values (((p q) (values 1 2)) ((r . s) (values 3 4 5)))
      (list p q r s))
    (do ((i 0 (+ i 1)) (k 99)) ((= i 3) (list i k)))
    (case 2 ((2) => (lambda (v) (* v 10))) (else 0))
    (guard (e ((eq? e 'a) => (lambda (v) v)) (else 'other)) (raise 'a))
    (guard (e (else 'ok)) (error "boom"))
    (begin (define-syntax inner-m (syntax-rules () ((_) 42))) (inner-m))))
"#;
    let (_, val) = run_source_captured(ok_src).unwrap();
    assert!(val.contains("#(1 2 3)"));
    assert!(val.contains("42"));

    // Exercise cyclic/shared vector write + read + formatting of all value types!
    let io_src = r##"
(let* ((v (vector 1 2))
       (out (open-output-string))
       (out2 (open-output-string)))
  (vector-set! v 0 v)
  (write v out)
  (let* ((r1 (read (open-input-string "#0=#(1 #0#)")))
         (r2 (read (open-input-string "#0=42")))
         (p (delay 99))
         (bv (bytevector 1 2 3))
         (bin-in (open-input-bytevector #u8(9 8)))
         (bin-out (open-output-bytevector)))
    (write-shared (list bv bv) out2)
    (write-u8 7 bin-out)
    (list
      (string? (get-output-string out))
      (vector? r1)
      r2
      (peek-u8 bin-in)
      (read-u8 bin-in)
      (read-bytevector 0 bin-in)
      (read-bytevector! bv bin-in 0 0)
      (read-string 0 (open-input-string "abc"))
      (string? (let ((o (open-output-string))) (display p o) (get-output-string o)))
      (string? (let ((o (open-output-string))) (display (eof-object) o) (get-output-string o)))
      (string? (let ((o (open-output-string))) (display (current-input-port) o) (get-output-string o)))
      (string? (let ((o (open-output-string))) (display (values 1 2) o) (get-output-string o)))
      (string? (let ((o (open-output-string))) (display (guard (e (else e)) (error "m")) o) (get-output-string o)))
      (number->string 255 16)
      (number->string 10 2)
      (number->string 10 8)
      (number->string 3/4 16)
      (floor-quotient -5 2)
      (floor-remainder -5 2)
      (truncate-quotient -5 2)
      (truncate-remainder -5 2)
      (min 1.0 +nan.0)
      (max +nan.0 1.0)
      (get-output-bytevector bin-out))))
"##;
    let (_, io_val) = run_source_captured(io_src).unwrap();
    assert!(io_val.contains("\"ff\""));
    assert!(io_val.contains("#u8(7)"));

    // Exercise compile-time validation error paths across `macros.rs` and `compiler.rs`!
    let bad_compile = [
        "(define-syntax)",
        "(define-syntax 123 (syntax-rules () ((_) 1)))",
        "(define-syntax m 123)",
        "(define-syntax m (not-syntax-rules () ((_) 1)))",
        "(define-syntax m (syntax-rules dots))",
        "(define-syntax m (syntax-rules 123 ((_) 1)))",
        "(define-syntax m (syntax-rules () 123))",
        "(define-syntax m (syntax-rules () ((_))))",
        "(define-syntax m (syntax-rules () ((_ x) x))) (m 1 2)",
        "(define-syntax m (syntax-rules () ((_ x ...) (list x)))) (m 1 2)",
        "(define-syntax m (syntax-rules () ((_ x) (list x ...)))) (m 1)",
        "(define-syntax m (syntax-rules () ((_ (x ...) (y ...)) (list (cons x y) ...)))) (m (1 2) (3))",
        "(define-syntax inf (syntax-rules () ((_) (inf)))) (inf)",
        "(let-syntax ())",
        "(let-syntax 123 1)",
        "(let-syntax (123) 1)",
        "(let-syntax ((m)) 1)",
        "(let-syntax ((123 (syntax-rules () ((_) 1)))) 1)",
        "(lambda)",
        "(case-lambda 123)",
        "(case-lambda (()))",
        "(let ())",
        "(let 123 1)",
        "(let (123) 1)",
        "(let ((x)) 1)",
        "(let loop 123 1)",
        "(let loop (123) 1)",
        "(let loop ((x)) 1)",
        "(let* ())",
        "(let* 123 1)",
        "(let* (123) 1)",
        "(let* ((x)) 1)",
        "(letrec ())",
        "(letrec 123 1)",
        "(letrec (123) 1)",
        "(letrec ((x)) 1)",
        "(let-values ())",
        "(let-values 123 1)",
        "(let-values (123) 1)",
        "(let-values (((x))) 1)",
        "(let*-values ())",
        "(let*-values 123 1)",
        "(let*-values (123) 1)",
        "(let*-values (((x))) 1)",
        "(do ())",
        "(do 123 (#t))",
        "(do (123) (#t))",
        "(do ((i)) (#t))",
        "(do () 123)",
        "(do () ())",
        "(define)",
        "(define (123) 1)",
        "(define 123 1)",
        "(define-values (a))",
        "(define-record-type a)",
        "(define-record-type 123 (c) p)",
        "(define-record-type a 123 p)",
        "(define-record-type a (123) p)",
        "(define-record-type a (c) 123)",
        "(define-record-type a (c 123) p)",
        "(define-record-type a (c) p 123)",
        "(define-record-type a (c) p (f))",
        "(define-record-type a (c) p (123 g))",
        "(define-record-type a (c) p (f 123))",
        "(define-record-type a (c) p (f g 123))",
        "(cond 123)",
        "(cond ())",
        "(case 1)",
        "(case 1 123)",
        "(case 1 ((1)))",
        "(guard (e))",
        "(guard 123 1)",
        "(guard () 1)",
        "(guard (e 123) 1)",
        "(parameterize ())",
        "(parameterize 123 1)",
        "(parameterize (123) 1)",
        "(parameterize ((p)) 1)",
        "(delay)",
        "(delay-force)",
        "(when #t)",
        "(unless #f)",
    ];
    for bad in bad_compile {
        let datums = tiny_scheme::parser::parse_program(bad)
            .unwrap_or_else(|e| panic!("expected parse ok for {bad:?}, got {e:?}"));
        let Err(err) = tiny_scheme::compiler::compile_program("bad.scm", bad, &datums) else {
            panic!("expected CompileError for {bad:?}");
        };
        assert!(!format!("{err}").is_empty());
    }
}

#[test]
fn runtime_new_primitives_error_paths_coverage() {
    let traps = [
        "(exact-integer-sqrt -1)",
        "(exact-integer-sqrt 4.0)",
        "(exact-integer-sqrt 1/2)",
        "(exact-integer-sqrt)",
        "(numerator)",
        "(denominator)",
        "(numerator +inf.0)",
        "(denominator +inf.0)",
        "(rationalize 1)",
        "(make-rectangular 1)",
        "(make-polar 1)",
        "(real-part)",
        "(imag-part)",
        "(magnitude)",
        "(angle)",
        "(floor/ 1 0)",
        "(floor/ 1.5 1)",
        "(floor/ 1)",
        "(truncate/ 1 0)",
        "(complex?)",
        "(rational?)",
        "(exact-integer?)",
        "(finite?)",
        "(infinite?)",
        "(nan?)",
        "(number->string)",
        "(number->string 1 3)",
        "(number->string 1.5 16)",
        "(string->number)",
        "(string->number \"1\" 99)",
        "(string->number 123)",
        "(quotient 1 0)",
        "(quotient 1.5 1)",
        "(even? 1.5)",
        "(odd?)",
        "(positive?)",
        "(negative?)",
        "(zero?)",
        "(abs)",
        "(min)",
        "(max)",
        "(square)",
        "(log)",
        "(atan)",
        "(expt 1)",
        "(expt 0 -1)",
        "(gcd 1.5)",
        "(lcm 1.5)",
        "(port?)",
        "(input-port?)",
        "(output-port?)",
        "(textual-port?)",
        "(binary-port?)",
        "(input-port-open?)",
        "(output-port-open?)",
        "(open-input-string)",
        "(open-input-string 1)",
        "(get-output-string)",
        "(get-output-string 1)",
        "(open-input-bytevector)",
        "(open-input-bytevector 1)",
        "(get-output-bytevector)",
        "(get-output-bytevector 1)",
        "(close-port)",
        "(close-port 1)",
        "(eof-object?)",
        "(read-string)",
        "(read-string 1 1)",
        "(write-char)",
        "(write-char 1)",
        "(write-string)",
        "(write-string 1)",
        "(write-string \"ab\" (open-output-string) 2 1)",
        "(write-string \"ab\" 1)",
        "(read-bytevector)",
        "(read-bytevector 1 1)",
        "(read-bytevector!)",
        "(read-bytevector! 1)",
        "(read-bytevector! #u8(1) (open-input-bytevector #u8(2)) 2 1)",
        "(read-bytevector! #u8(1) 1)",
        "(write-u8)",
        "(write-u8 300 (open-output-bytevector))",
        "(write-u8 1 1)",
        "(write-bytevector)",
        "(write-bytevector 1)",
        "(write-bytevector #u8(1) (open-output-bytevector) 2 1)",
        "(write-bytevector #u8(1) 1)",
        "(display)",
        "(display 1 2)",
        "(newline 1 2)",
        "(newline 1)",
        "(get-environment-variable)",
        "(get-environment-variable 1)",
        "(file-exists?)",
        "(file-exists? 1)",
        "(delete-file)",
        "(delete-file 1)",
        "(open-input-file)",
        "(open-input-file 1)",
        "(error)",
        "(error \"unhandled\")",
        "(error-object?)",
        "(error-object-message)",
        "(error-object-message 1)",
        "(error-object-irritants)",
        "(error-object-irritants 1)",
        "(read-error?)",
        "(file-error?)",
        "(promise?)",
        "(__unpack-values)",
        "(__make-promise-box 1)",
        "(__promise-done?)",
        "(__promise-done? 1)",
        "(__promise-val)",
        "(__promise-val 1)",
        "(__promise-set! 1 2)",
        "(__promise-set! 1 #t 2)",
        "(__make-record)",
        "(__record-is? 1)",
        "(__record-ref 1)",
        "(__record-ref 1 0)",
        "(__record-set! 1 2)",
        "(__record-set! 1 0 2)",
        "(eval)",
        "(case-lambda ((x) x))",
        "((case-lambda ((x) x)) 1 2)",
    ];
    for t in traps {
        // `(case-lambda ...)` alone succeeds; only invoke traps for the invalid ones!
        if t == "(case-lambda ((x) x))" {
            assert!(run_source_captured(t).is_ok());
            continue;
        }
        assert!(
            run_source_captured(t).is_err(),
            "expected runtime trap for {t:?}"
        );
    }
}

#[test]
fn unquoted_lambda_cannot_shift_the_apply_dispatcher() {
    let (_, value) = run_source_captured("((car `(,(lambda (x) x))) 42)").unwrap();
    assert_eq!(value, "42");
}
