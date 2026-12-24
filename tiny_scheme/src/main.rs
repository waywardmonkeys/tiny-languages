//! R7RS-small Scheme CLI & interactive REPL running on `execution_tape`.

use execution_tape::disasm::disassemble;
use execution_tape::vm::Limits;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use tiny_scheme::compiler::{VAL_VOID, compile_program};
use tiny_scheme::parser::parse_program;
use tiny_scheme::runtime::{SchemeHostState, run_compiled};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1);
    let mut disasm_only = false;
    let mut file_path: Option<PathBuf> = None;

    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "tiny_scheme [--disasm] [FILE.scm]\n\
                     Compiles an R7RS-small Scheme subset (with proper tail calls) to execution_tape.\n\
                     With no FILE, opens an interactive Scheme REPL (type (exit) or bye to quit)."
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
        let datums = parse_program(&source)?;
        let (compiled, entry) = compile_program(path.to_string_lossy(), &source, &datums)?;
        if disasm_only {
            print!("{}", disassemble(compiled.verified.program()));
            return Ok(());
        }
        let state = SchemeHostState::new(io::stdout());
        let limits = Limits {
            fuel: 10_000_000,
            ..Limits::default()
        };
        let (vm, res) = run_compiled(&compiled, entry, state, limits)?;
        if res != VAL_VOID {
            println!("=> {}", vm.host().state().format_val(res, true));
        }
        return Ok(());
    }

    run_repl()
}

fn run_repl() -> Result<(), Box<dyn std::error::Error>> {
    println!("TINY SCHEME ON EXECUTION_TAPE (R7RS-small subset with TCO)");
    println!("Type Scheme expressions; (exit) or bye to quit.");

    let mut history = String::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut line = String::new();

    loop {
        print!("scm> ");
        stdout.flush()?;
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.eq_ignore_ascii_case("bye") || trimmed == "(exit)" {
            break;
        }
        let candidate = format!("{history}\n{trimmed}\n");
        let datums = match parse_program(&candidate) {
            Ok(d) => d,
            Err(err) => {
                println!("? {err}");
                continue;
            }
        };
        let (compiled, entry) = match compile_program("repl.scm", &candidate, &datums) {
            Ok(c) => c,
            Err(err) => {
                println!("? {err}");
                continue;
            }
        };
        let state = SchemeHostState::new(io::stdout());
        let limits = Limits {
            fuel: 10_000_000,
            ..Limits::default()
        };
        match run_compiled(&compiled, entry, state, limits) {
            Ok((vm, res)) => {
                if res != VAL_VOID {
                    println!("{}", vm.host().state().format_val(res, true));
                }
                if let Ok(line_datums) = parse_program(trimmed) {
                    let is_def = line_datums.iter().any(|d| {
                        d.as_list()
                            .and_then(|l| l.first().and_then(|h| h.as_symbol()))
                            .is_some_and(|s| matches!(s, "define" | "set!"))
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
