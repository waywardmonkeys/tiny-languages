use tiny_logo::compiler::compile_program;
use tiny_logo::parser::{compiled_grammar, parse_program};
use tiny_logo::runtime::run_source_captured;

#[test]
fn square_geometry_and_turtle_coordinates() {
    let src = "\
REPEAT 4 [
  FD 100
  RT 90
]
PRINT XCOR
PRINT YCOR
PRINT HEADING
";
    let (out, state) = run_source_captured(src).unwrap();
    assert_eq!(state.segments.len(), 4);
    assert!(state.x.abs() < 1e-9);
    assert!(state.y.abs() < 1e-9);
    assert!(state.heading.abs() < 1e-9 || (state.heading - 360.0).abs() < 1e-9);
    assert_eq!(out, "0\n0\n0\n");
}

#[test]
fn procedures_recursion_make_repcount_and_trig() {
    let src = "\
TO SPIRAL :n :step
  IF :n = 0 [ STOP ]
  FD :step
  RT 90
  SPIRAL :n - 1 :step + 5
END

MAKE \"total 0
REPEAT 5 [
  MAKE \"total :total + REPCOUNT
]
PRINT :total
PRINT ROUND SIN 90
PRINT ROUND COS 0
SPIRAL 4 10
";
    let (out, state) = run_source_captured(src).unwrap();
    assert_eq!(out, "15\n1\n1\n");
    assert_eq!(state.segments.len(), 4);
}

#[test]
fn pen_up_down_colors_arc_and_mixed_case_rejected() {
    let src = "\
SETPENCOLOR \"red
FD 50
PU
FD 50
PD
SETPENCOLOR [10 20 30]
SETPENSIZE 3
ARC 180 40
";
    let (_, state) = run_source_captured(src).unwrap();
    // 1 segment from FD 50 (PU skipped second FD) + arc segments
    assert!(state.segments.len() > 20);
    assert_eq!(state.segments[0].color, (220, 30, 30));
    assert_eq!(state.segments.last().unwrap().color, (10, 20, 30));
    assert!((state.segments.last().unwrap().width - 3.0).abs() < 1e-9);

    // Mixed case keywords are NOT recognized as built-in commands (compile fails as unknown proc)
    assert!(run_source_captured("FoRwArD 10").is_err());
    assert!(!compiled_grammar().effective_rules().is_empty());
}

#[test]
fn examples_compile_bind_source_maps_and_render_png_and_svg() {
    for (name, src, min_segs) in [
        (
            "spirograph.logo",
            include_str!("../examples/spirograph.logo"),
            200,
        ),
        ("koch.logo", include_str!("../examples/koch.logo"), 700),
        ("tree.logo", include_str!("../examples/tree.logo"), 250),
    ] {
        let prog = parse_program(src).unwrap();
        let (compiled, _) = compile_program(name, src, &prog).unwrap();
        assert!(
            compiled
                .source_map
                .bind(compiled.verified.program())
                .is_ok()
        );

        let (_, state) = run_source_captured(src).unwrap();
        assert!(
            state.segments.len() >= min_segs,
            "{name} drew only {} segments",
            state.segments.len()
        );

        let svg = state.render_svg(400, 400);
        assert!(svg.starts_with("<svg ") && svg.contains("<line "));

        let png = state.render_png(128, 128);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(png.len() > 1000);
    }
}

#[test]
fn deep_self_tail_recursion_runs_in_constant_stack() {
    // execution_tape default max call depth is small (e.g. 64-1024); 25,000 recursive
    // calls ONLY succeed because tiny_logo compiles self-tail-calls into O(1) loops!
    let src = "\
TO COUNTDOWN :n :acc
  IF :n = 0 [
    PRINT :acc
    STOP
  ]
  COUNTDOWN :n - 1 :acc + :n
END

COUNTDOWN 25000 0
";
    let (out, _) = run_source_captured(src).unwrap();
    // 25000 * 25001 / 2 = 312,512,500
    assert_eq!(out, "312512500\n");
}

#[test]
fn polyspi_example_runs_and_renders() {
    let src = include_str!("../examples/polyspi.logo");
    let prog = parse_program(src).unwrap();
    let (compiled, _) = compile_program("polyspi.logo", src, &prog).unwrap();
    assert!(
        compiled
            .source_map
            .bind(compiled.verified.program())
            .is_ok()
    );
    let (_, state) = run_source_captured(src).unwrap();
    assert!(state.segments.len() > 200);
}

#[test]
fn cli_and_extra_logo_commands_coverage() {
    use std::process::Command;

    // Exercise extra Logo commands: CLEAN, CS, HOME, SETX, SETY, HT, ST, PRINT word/list,
    // SQRT, ABS, MINUS, RANDOM, all relational ops, named colors, show_turtle rendering!
    let src = r#"
CS
CLEAN
ST
SETX 20
SETY 30
HOME
SETPENCOLOR "gold
SETPENCOLOR "navy
SETPENCOLOR "teal
SETPENCOLOR "pink
SETPENCOLOR "black
SETPENCOLOR "green
SETPENCOLOR "cyan
SETPENCOLOR "magenta
SETPENCOLOR "yellow
SETPENCOLOR "white
SETPENCOLOR "tan
SETPENCOLOR "aqua
SETPENCOLOR "salmon
SETPENCOLOR "purple
SETPENCOLOR "orange
SETPENCOLOR "gray
SETPENCOLOR "unknowncolor
PRINT "hello
PRINT [turtle graphics]
PRINT SQRT 16
PRINT ABS MINUS 9
PRINT RANDOM 5
PRINT (1 < 2) + (2 <= 2) + (3 > 1) + (3 >= 3) + (1 <> 2) + (2 = 2)
FD +10
HT
ST
"#;
    let (out, state) = run_source_captured(src).unwrap();
    assert!(out.contains("hello\n"));
    assert!(out.contains("turtle graphics\n"));
    assert!(out.contains("4\n"));
    assert!(out.contains("9\n"));
    assert!(out.contains("6\n"));
    assert!(state.show_turtle);
    assert!(state.render_svg(100, 100).contains("<polygon "));
    assert_eq!(&state.render_png(64, 64)[..8], b"\x89PNG\r\n\x1a\n");

    // Compile error paths (duplicate proc, wrong arity)
    let dup = parse_program("TO F\nEND\nTO F\nEND\n").unwrap();
    let dup_err = compile_program("dup.logo", "TO F\nEND\nTO F\nEND\n", &dup)
        .err()
        .unwrap();
    assert!(dup_err.to_string().contains("duplicate"));
    let arity = parse_program("TO F :a\nFD :a\nEND\nF 1 2\n").unwrap();
    let arity_err = compile_program("arity.logo", "TO F :a\nFD :a\nEND\nF 1 2\n", &arity)
        .err()
        .unwrap();
    assert!(arity_err.to_string().contains("expects 1"));

    // CLI paths: --help, --disasm, SVG output, PNG output, -W/-H/-o, error flags
    let bin = env!("CARGO_BIN_EXE_tiny_logo");
    let help = Command::new(bin).arg("--help").output().unwrap();
    assert!(help.status.success());

    let ex = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/spirograph.logo");
    let dis = Command::new(bin).args(["--disasm", ex]).output().unwrap();
    assert!(dis.status.success());
    assert!(!dis.stdout.is_empty());

    let tmp_svg = std::env::temp_dir().join("tiny_logo_cli_test.svg");
    let tmp_png = std::env::temp_dir().join("tiny_logo_cli_test.png");
    let r1 = Command::new(bin)
        .args([
            ex,
            "-o",
            tmp_svg.to_str().unwrap(),
            "-W",
            "120",
            "-H",
            "120",
        ])
        .output()
        .unwrap();
    assert!(r1.status.success());
    assert!(std::fs::read_to_string(&tmp_svg).unwrap().contains("<svg "));

    let r2 = Command::new(bin)
        .args([
            ex,
            tmp_png.to_str().unwrap(),
            "--width",
            "64",
            "--height",
            "64",
        ])
        .output()
        .unwrap();
    assert!(r2.status.success());
    assert_eq!(&std::fs::read(&tmp_png).unwrap()[..8], b"\x89PNG\r\n\x1a\n");

    let _ = std::fs::remove_file(&tmp_svg);
    let _ = std::fs::remove_file(&tmp_png);

    assert!(
        !Command::new(bin)
            .args([ex, "bad.bmp"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        !Command::new(bin)
            .arg("--bogus")
            .output()
            .unwrap()
            .status
            .success()
    );
}

#[test]
fn logo_output_statement_coverage() {
    let src = "\
TO EARLY :x
  FD :x
  OUTPUT :x * 2
  FD 999
END
EARLY 25
";
    let (_, state) = run_source_captured(src).unwrap();
    assert_eq!(state.segments.len(), 1);
    assert!((state.y - 25.0).abs() < 1e-9);
}

#[test]
fn malformed_logo_syntax_errors() {
    for bad in [
        "REPEAT 4 [ FD 10",
        "FD (1 + 2",
        "TO FOO\nFD 10\n",
        "FD",
        "SETXY 10",
        "MAKE \"x",
        "SETPENCOLOR [1 2]",
        "ARC 90",
        "]",
    ] {
        let err = parse_program(bad).expect_err(&format!("expected parse error for {bad:?}"));
        assert!(!err.to_string().is_empty());
    }
}

#[test]
fn runtime_edge_cases_and_bg_coverage() {
    use tiny_logo::runtime::LogoHostState;

    let src = "\
MAKE \"flag 1
IF :flag [ PRINT 1.5 ]
FD 0
PU
ARC 90 30
PD
ARC 0 30
ARC 90 0
";
    let (out, state) = run_source_captured(src).unwrap();
    assert_eq!(out, "1.5\n");
    let custom = state.with_bg((10, 20, 30));
    assert_eq!(custom.bg_color, (10, 20, 30));
    assert_eq!(&custom.render_png(32, 32)[..8], b"\x89PNG\r\n\x1a\n");

    let _ = LogoHostState::new(Vec::<u8>::new()).with_bg((0, 0, 0));
    // RANDOM 0 runtime trap
    assert!(run_source_captured("PRINT RANDOM 0").is_err());
    // Unbound global variable trap
    assert!(run_source_captured("PRINT :NO_SUCH_VAR").is_err());
}

#[test]
fn make_mutates_procedure_parameter_coverage() {
    let src = "\
TO MUT :x
  MAKE \"x :x + 10
  PRINT :x
END
MUT 32
";
    let (out, _) = run_source_captured(src).unwrap();
    assert_eq!(out, "42\n");
}
