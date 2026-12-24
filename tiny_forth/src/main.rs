//! Forth-2012 Core CLI & interactive `ok` REPL running on `execution_tape`.

use execution_tape::disasm::disassemble;
use execution_tape::vm::Limits;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use tiny_forth::compiler::compile_program;
use tiny_forth::parser::parse_program;
use tiny_forth::runtime::{ForthHostState, run_compiled};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1);
    let mut disasm_only = false;
    let mut file_path: Option<PathBuf> = None;

    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "tiny_forth [--disasm] [FILE.fs]\n\
                     Compiles a Forth-2012 Core subset to execution_tape.\n\
                     With no FILE, opens an interactive Forth REPL (type BYE to quit)."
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
        let parsed = parse_program(&source)?;
        let (compiled, entry) = compile_program(path.to_string_lossy(), &source, &parsed)?;
        if disasm_only {
            print!("{}", disassemble(compiled.verified.program()));
            return Ok(());
        }
        let stdin = io::stdin();
        let stdout = io::stdout();
        let state = ForthHostState::new(stdin.lock(), stdout.lock());
        let limits = Limits {
            fuel: 10_000_000,
            ..Limits::default()
        };
        run_compiled(&compiled, entry, state, limits)?;
        return Ok(());
    }

    run_repl()
}

fn run_repl() -> Result<(), Box<dyn std::error::Error>> {
    println!("TINY FORTH ON EXECUTION_TAPE (Forth-2012 Core subset)");
    println!("Type Forth words or colon definitions; BYE to exit, DISASM to view bytecode.");

    let mut session_defs = String::new();
    let mut data_stack: Vec<i64> = Vec::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut line = String::new();

    loop {
        print!("  ok\n> ");
        stdout.flush()?;
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let upper = trimmed.to_ascii_uppercase();
        if upper == "BYE" {
            break;
        }
        if upper == "DISASM" {
            match parse_program(&session_defs)
                .map_err(|e| e.to_string())
                .and_then(|p| {
                    compile_program("repl.fs", &session_defs, &p).map_err(|e| e.to_string())
                }) {
                Ok((compiled, _)) => print!("{}", disassemble(compiled.verified.program())),
                Err(e) => unreachable!("REPL session_defs are validated on entry: {e}"),
            }
            continue;
        }

        // Compile cumulative definitions + current line, seeding stack from previous turn
        let candidate = format!("{session_defs}\n{trimmed}\n");
        let parsed = match parse_program(&candidate) {
            Ok(p) => p,
            Err(e) => {
                println!("? {e}");
                continue;
            }
        };
        let (compiled, entry) = match compile_program("repl.fs", &candidate, &parsed) {
            Ok(c) => c,
            Err(e) => {
                println!("? {e}");
                continue;
            }
        };

        // Keep colon/variable/constant definitions for subsequent lines; run only the new
        // interactive expression on top of the persistent stack when the line is not purely defs.
        let line_parsed = parse_program(trimmed)?;
        let has_defs = line_parsed
            .items
            .iter()
            .any(|it| !matches!(it, tiny_forth::ast::TopItem::Exec(_)));
        if has_defs {
            session_defs.push_str(trimmed);
            session_defs.push('\n');
        }

        let mut state = ForthHostState::new(io::empty(), io::stdout());
        if !has_defs {
            state.data_stack = data_stack.clone();
        }
        let limits = Limits {
            fuel: 10_000_000,
            ..Limits::default()
        };
        match run_compiled(&compiled, entry, state, limits) {
            Ok(vm) => {
                data_stack = vm.host().state().data_stack.clone();
            }
            Err(trap) => {
                println!("? TRAP: {trap:?}");
                data_stack.clear();
            }
        }
    }
    Ok(())
}
