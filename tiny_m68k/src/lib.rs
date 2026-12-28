//! Direct Motorola 68000 (Classic 68K Mac `CODE` resource) binary translator to
//! verified `execution_tape` bytecode!
//!
//! Translates 68000 machine code directly into `execution_tape` functions
//! without going through a C decompiler:
//! - Architectural CPU state (`D0..D7`, `A0..A7`, `CCR` flags `X/N/Z/V/C`) lives
//!   in `execution_tape` globals (`0..=20`), so every basic block / translated
//!   68K function shares exact register state across `JSR`/`RTS` and indirect
//!   calls (`JSR (A2)`, `JMP (A0)`).
//! - The shared C runtime checks a complete big-endian word or longword before
//!   each access. Byte operations still use `c.load8u` and `c.store8`,
//!   and the full Classic Mac address space (`CODE 1..N`, `A5` globals, patched
//!   `A5` Jump Table) is embedded in the tape's `TINYC\0\0\0` static data blob!
//! - Classic Mac A-line traps (`0xA000..0xAFFF`) lower directly to named
//!   `execution_tape` `host_call` instructions (`Mac_InitFonts`, `Mac_Random`,
//!   `Mac_TickCount`, `Mac_UnpackBits`, `Mac_Open_Sys`, etc.)!

pub mod decoder;
pub mod translator;
