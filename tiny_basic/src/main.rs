//! Tiny BASIC CLI & classic interactive REPL (`LIST`, `RUN`, `CLEAR`, `DISASM`,
//! line entry/deletion, and file execution) running on `execution_tape`.

use execution_tape::disasm::disassemble;
use execution_tape::vm::Limits;
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use tiny_basic::compiler::compile_program;
use tiny_basic::parser::{parse_program, parse_statements};
use tiny_basic::runtime::{BasicHostState, run_compiled};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1);
    let mut disasm_only = false;
    let mut file_path: Option<PathBuf> = None;

    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "tiny_basic [--disasm] [FILE.bas]\n\
                     Compiles Tiny BASIC (Allison 1975/76, literal & computed GOTO/GOSUB) to execution_tape.\n\
                     With no FILE, opens an interactive Tiny BASIC REPL (LIST, RUN, CLEAR, DISASM, BYE)."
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
        let compiled = compile_program(path.to_string_lossy(), &source, &parsed)?;
        if disasm_only {
            print!("{}", disassemble(compiled.verified.program()));
            return Ok(());
        }
        let stdin = io::stdin();
        let stdout = io::stdout();
        let state = BasicHostState::new(stdin.lock(), stdout.lock());
        let limits = Limits {
            fuel: 10_000_000,
            ..Limits::default()
        };
        run_compiled(&compiled, state, limits)?;
        return Ok(());
    }

    run_repl()
}

fn assemble_source(lines: &BTreeMap<u16, String>) -> String {
    let mut out = String::new();
    for (num, text) in lines {
        out.push_str(&format!("{num} {text}\n"));
    }
    out
}

fn run_repl() -> Result<(), Box<dyn std::error::Error>> {
    println!("TINY BASIC ON EXECUTION_TAPE (Allison 1976 / computed GOTO & GOSUB)");
    println!("Commands: LIST, RUN, CLEAR, DISASM, BYE");

    let mut program_lines: BTreeMap<u16, String> = BTreeMap::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut input = String::new();

    loop {
        print!("OK\n> ");
        stdout.flush()?;
        input.clear();
        if stdin.lock().read_line(&mut input)? == 0 {
            break;
        }
        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Check if it starts with a line number
        if let Some(first_byte) = trimmed.as_bytes().first()
            && first_byte.is_ascii_digit()
        {
            let digits_end = trimmed.bytes().take_while(u8::is_ascii_digit).count();
            let num: u16 = match trimmed[..digits_end].parse() {
                Ok(n) if (1..=32767).contains(&n) => n,
                _ => {
                    println!("?LINE NUMBER ERROR");
                    continue;
                }
            };
            let rest = trimmed[digits_end..].trim();
            if rest.is_empty() {
                program_lines.remove(&num);
            } else {
                // Validate syntax immediately on entry
                match parse_statements(rest) {
                    Ok(_) => {
                        program_lines.insert(num, rest.to_string());
                    }
                    Err(e) => println!("?SYNTAX ERROR: {e}"),
                }
            }
            continue;
        }

        let upper = trimmed.to_ascii_uppercase();
        match upper.as_str() {
            "BYE" | "QUIT" | "EXIT" => break,
            "CLEAR" => program_lines.clear(),
            "LIST" => {
                for (num, text) in &program_lines {
                    println!("{num} {text}");
                }
            }
            "DISASM" => {
                let src = assemble_source(&program_lines);
                match parse_program(&src)
                    .map_err(|e| e.to_string())
                    .and_then(|p| compile_program("repl.bas", &src, &p).map_err(|e| e.to_string()))
                {
                    Ok(compiled) => print!("{}", disassemble(compiled.verified.program())),
                    Err(e) => println!("?ERROR: {e}"),
                }
            }
            "RUN" => {
                let src = assemble_source(&program_lines);
                let parsed = parse_program(&src).expect("REPL lines are validated on entry");
                let compiled = match compile_program("repl.bas", &src, &parsed) {
                    Ok(c) => c,
                    Err(e) => {
                        println!("?COMPILE ERROR: {e}");
                        continue;
                    }
                };
                let state = BasicHostState::new(stdin.lock(), io::stdout());
                let limits = Limits {
                    fuel: 10_000_000,
                    ..Limits::default()
                };
                if let Err(trap) = run_compiled(&compiled, state, limits) {
                    println!("?RUNTIME TRAP: {trap:?}");
                }
            }
            _ => {
                // Direct immediate execution of a single statement
                let src = format!("1 {trimmed}\n");
                match parse_program(&src)
                    .map_err(|e| e.to_string())
                    .and_then(|p| {
                        compile_program("immediate.bas", &src, &p).map_err(|e| e.to_string())
                    }) {
                    Ok(compiled) => {
                        let state = BasicHostState::new(stdin.lock(), io::stdout());
                        let limits = Limits {
                            fuel: 1_000_000,
                            ..Limits::default()
                        };
                        if let Err(trap) = run_compiled(&compiled, state, limits) {
                            println!("?RUNTIME TRAP: {trap:?}");
                        }
                    }
                    Err(e) => println!("?ERROR: {e}"),
                }
            }
        }
    }
    Ok(())
}
