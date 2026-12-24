//! Logo turtle graphics CLI: compiles a `.logo` program to `execution_tape`,
//! runs the turtle, and writes the rendered PNG or SVG image!
//!
//! Usage:
//!     tiny_logo <input.logo> <output.png|output.svg> [--width 800] [--height 800] [--disasm]

use execution_tape::disasm::disassemble;
use execution_tape::vm::Limits;
use std::io;
use std::path::PathBuf;
use tiny_logo::compiler::compile_program;
use tiny_logo::parser::parse_program;
use tiny_logo::runtime::{LogoHostState, run_compiled};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut width: u32 = 800;
    let mut height: u32 = 800;
    let mut disasm_only = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "tiny_logo <INPUT.logo> <OUTPUT.png|OUTPUT.svg> [--width N] [--height N] [--disasm]\n\
                     Compiles Logo turtle graphics (parsed with arbeto) to execution_tape\n\
                     and saves the rendered drawing as a PNG or SVG image."
                );
                return Ok(());
            }
            "--disasm" => disasm_only = true,
            "--width" | "-W" => {
                let v = args.next().ok_or("--width requires a pixel count")?;
                width = v.parse()?;
            }
            "--height" | "-H" => {
                let v = args.next().ok_or("--height requires a pixel count")?;
                height = v.parse()?;
            }
            "-o" | "--output" => {
                let v = args.next().ok_or("-o requires an output path")?;
                output_path = Some(PathBuf::from(v));
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}").into());
            }
            other => {
                if input_path.is_none() {
                    input_path = Some(PathBuf::from(other));
                } else if output_path.is_none() {
                    output_path = Some(PathBuf::from(other));
                } else {
                    return Err(format!("unexpected extra argument: {other}").into());
                }
            }
        }
    }

    let input = input_path.ok_or(
        "usage: tiny_logo <INPUT.logo> <OUTPUT.png|OUTPUT.svg> [--width 800] [--height 800]",
    )?;
    let source = std::fs::read_to_string(&input)?;
    let program = parse_program(&source)?;
    let (compiled, entry) = compile_program(input.to_string_lossy(), &source, &program)?;

    if disasm_only {
        print!("{}", disassemble(compiled.verified.program()));
        return Ok(());
    }

    let output = output_path
        .ok_or("missing output file path (e.g. out.png or out.svg); pass --help for usage")?;

    let state = LogoHostState::new(io::stdout());
    let limits = Limits {
        fuel: 50_000_000,
        ..Limits::default()
    };
    let vm = run_compiled(&compiled, entry, state, limits)?;
    let turtle = vm.host().state();

    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "png".into());

    match ext.as_str() {
        "svg" => {
            let svg = turtle.render_svg(width, height);
            std::fs::write(&output, svg)?;
        }
        "png" => {
            let png = turtle.render_png(width, height);
            std::fs::write(&output, png)?;
        }
        other => {
            return Err(format!("unsupported output format '.{other}' (use .png or .svg)").into());
        }
    }

    eprintln!(
        "Wrote {} ({}x{}, {} turtle segments)",
        output.display(),
        width,
        height,
        turtle.segments.len()
    );
    Ok(())
}
