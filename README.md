# tiny-languages

Six classic tiny programming languages parsed with [`arbeto`](https://github.com/forest-rs/interloko) and compiled directly to verified [`execution_tape`](https://github.com/forest-rs/execution) bytecode with `SourceMap` spans and interactive REPLs / renderers.

## Languages

- **[`tiny_basic`](tiny_basic/README.md)** — Dennis Allison's Tiny BASIC (1976) + Li-Chen Wang's Palo Alto Tiny BASIC (`FOR`/`NEXT`/`STEP`, `@(i)` array, `RND`/`ABS`/`SIZE`, computed `GOTO`/`GOSUB`, multi-statement lines, `PRINT` formatting, REPL). See [`tiny_basic/README.md`](tiny_basic/README.md) for all reference links and local PDFs in `tiny_basic/docs/`.
- **[`tiny_forth`](tiny_forth/README.md)** — Forth-2012 Core subset (64-bit cells, colon definitions compiled to native `execution_tape` functions, `RECURSE`, `IF`/`ELSE`/`THEN`, `BEGIN`/`UNTIL`/`WHILE`/`REPEAT`/`AGAIN`, `DO`/`LOOP`/`+LOOP`/`I`/`J`/`LEAVE`, return stack, `VARIABLE`/`CONSTANT`, linear byte/cell memory, strings, `ok` REPL, 538 `core.fr` assertions). See [`tiny_forth/README.md`](tiny_forth/README.md) for all reference links and `tiny_forth/docs/`.
- **[`tiny_lisp`](tiny_lisp/README.md)** — McCarthy LISP 1.5 (1960 / 1962) with the 7 primitives, `LAMBDA`, `LABEL` self-recursion, `DEFUN`/`DEFINE`, dotted pairs, and McCarthy's 1960 metacircular `EVAL.` running in `tiny_lisp/examples/metacircular.lisp`. See [`tiny_lisp/README.md`](tiny_lisp/README.md) for all reference links and `tiny_lisp/docs/`.
- **[`tiny_scheme`](tiny_scheme/README.md)** — R7RS-small Scheme subset (true Lisp-1 lexical closures, `set!`, **proper tail calls** via native VM instructions, variadic `lambda`, `apply`, `let`/`let*`/`letrec`/named `let`, `quasiquote`/`,`/`,@`, vectors, strings, floats/ints, REPL, 272 `r7rs-tests.scm` assertions). See [`tiny_scheme/README.md`](tiny_scheme/README.md) for all reference links and `tiny_scheme/docs/`.
- **[`tiny_c`](tiny_c/README.md)** — ANSI C89 (ISO C90) subset (`void`/`char`/`short`/`int`/`long`, signed/unsigned, pointers, arrays, `struct`, `enum`, `typedef`, `sizeof`, full 15-level expression precedence, `if`/`else`/`while`/`do`/`for`/`switch`/`break`/`continue`/`return`, linear byte memory + heap/stack, `printf`/`malloc`/`string.h`, REPL). See [`tiny_c/README.md`](tiny_c/README.md) and `tiny_c/docs/`.
- **[`tiny_logo`](tiny_logo/README.md)** — UCBLogo-inspired Logo turtle graphics (`TO`/`END` recursive procedures with **proper self-tail-recursion**, `REPEAT`/`REPCOUNT`, `IF`/`IFELSE`, `MAKE`, `FD`/`BK`/`RT`/`LT`/`PU`/`PD`/`SETXY`/`ARC`/`SETPENCOLOR`/`SETPENSIZE`, native `f64` trig & math on `execution_tape`, rendering standalone `.png` & `.svg` images). See [`tiny_logo/README.md`](tiny_logo/README.md) for all reference links and `tiny_logo/docs/`.

## Parsers

Edit the `.arbeto` file in a language’s `src/` directory. Cargo runs
[`scripts/build_parser.rs`](scripts/build_parser.rs) to generate Rust from that
grammar. Successful program parses go straight to AST construction. If the
generated parser rejects input, the interpreter retries the same source and
offset to give the caller detailed expectations and byte ranges.

BASIC reuses one generated parser for the numbered lines in a program.
Its REPL uses the runtime grammar for unnumbered statements. Each language
also exposes `parser::compiled_grammar()` for inspection and dialects.

## Tape compatibility

This workspace uses [`execution_tape` 0.3](https://docs.rs/execution_tape/0.3.0/execution_tape/)
and wire format 0.7. Rebuild older `.tape` files and their source maps together.
Rebuild the browser runtime with `make wasm` before loading the new tapes.

## Running

```sh
cargo test --workspace
cargo run -p tiny_basic  -- tiny_basic/examples/fibonacci.bas
cargo run -p tiny_forth  -- tiny_forth/examples/fibonacci.fs
cargo run -p tiny_lisp   -- tiny_lisp/examples/metacircular.lisp
cargo run -p tiny_scheme -- tiny_scheme/examples/sicp_demo.scm
cargo run -p tiny_logo   -- tiny_logo/examples/spirograph.logo /tmp/spirograph.png
cargo run -p tiny_c      -- tiny_c/examples/quicksort.c
```
