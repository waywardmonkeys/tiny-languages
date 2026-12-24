//! LISP 1.5 CLI & interactive REPL running on `execution_tape`.

use execution_tape::disasm::disassemble;
use execution_tape::vm::Limits;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use tiny_lisp::compiler::compile_program;
use tiny_lisp::parser::parse_program;
use tiny_lisp::runtime::{LispHostState, run_compiled};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1);
    let mut disasm_only = false;
    let mut file_path: Option<PathBuf> = None;

    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "tiny_lisp [--disasm] [FILE.lisp]\n\
                     Compiles McCarthy LISP 1.5 (1960/1962) to execution_tape.\n\
                     With no FILE, opens an interactive LISP 1.5 REPL (BYE to quit)."
                );
                return Ok(());
            }
            "--disasm" => disasm_only = true,
            other => {
                if file_path.is_some() {
                    return Err(format!("unexpected argument: {other}").into());
                }
                file_path = Some(PathBuf::from(other));
            }
        }
    }

    if let Some(path) = file_path {
        let source = std::fs::read_to_string(&path)?;
        let exprs = parse_program(&source)?;
        let (compiled, entry) = compile_program(path.to_string_lossy(), &source, &exprs)?;
        if disasm_only {
            print!("{}", disassemble(compiled.verified.program()));
            return Ok(());
        }
        let state = LispHostState::new(io::stdout());
        let limits = Limits {
            fuel: 10_000_000,
            ..Limits::default()
        };
        let (vm, res) = run_compiled(&compiled, entry, state, limits)?;
        println!("=> {}", vm.host().state().format_val(res));
        return Ok(());
    }

    run_repl()
}

fn run_repl() -> Result<(), Box<dyn std::error::Error>> {
    println!("TINY LISP 1.5 ON EXECUTION_TAPE (McCarthy 1960 / 1962)");
    println!("Type S-expressions (DEFUN, DEFINE, LAMBDA, LABEL, COND...); BYE to quit.");

    let mut history = String::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut line = String::new();

    loop {
        print!("lisp> ");
        stdout.flush()?;
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.eq_ignore_ascii_case("BYE") || trimmed.eq_ignore_ascii_case("(BYE)") {
            break;
        }
        let candidate = format!("{history}\n{trimmed}\n");
        let exprs = match parse_program(&candidate) {
            Ok(e) => e,
            Err(err) => {
                println!("? {err}");
                continue;
            }
        };
        let (compiled, entry) = match compile_program("repl.lisp", &candidate, &exprs) {
            Ok(c) => c,
            Err(err) => {
                println!("? {err}");
                continue;
            }
        };
        let state = LispHostState::new(io::stdout());
        let limits = Limits {
            fuel: 10_000_000,
            ..Limits::default()
        };
        match run_compiled(&compiled, entry, state, limits) {
            Ok((vm, res)) => {
                println!("{}", vm.host().state().format_val(res));
                // Persist DEFUN / DEFINE / SETQ definitions across turns
                if let Ok(line_exprs) = parse_program(trimmed) {
                    let is_def = line_exprs.iter().any(|e| {
                        e.as_list()
                            .and_then(|l| l.first().and_then(|h| h.as_symbol()))
                            .is_some_and(|s| matches!(s, "DEFUN" | "DEFINE" | "SETQ"))
                    });
                    if is_def {
                        history.push_str(trimmed);
                        history.push('\n');
                    }
                }
            }
            Err(trap) => println!("? TRAP: {trap:?}"),
        }
    }
    Ok(())
}
