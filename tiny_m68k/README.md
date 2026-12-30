# Direct 68000 translation

The translator lowers reachable instructions into chunks of at most 160
instructions. A byte-indexed branch table selects dense targets. Sparse
chunks use binary search. A zero return PC finishes execution. Other
untranslated transfers raise `TRAP_UNMAPPED_PC`.

Memory uses the C runtime with byte addresses. New tapes require
`m68k.load16be`, `m68k.load32be`, `m68k.store16be` and `m68k.store32be`. The host checks
an entire range before a store and charges one extra fuel per byte. Loads
zero-extend and stores keep the low bits. Unaligned accesses are allowed.
Only byte zero aliases 0xfc. Hardware accesses starting at or above
0x400000 read as zero and ignore writes. The Mac trap bridge remains
little-endian.

The `TINY68K` marker with version byte 1 identifies the debugger conventions.
An instruction span is its original address plus one. Dispatch and return
bookkeeping have no guest address. Globals 0–7 hold D0–D7, 8–15 hold A0–A7,
16–20 hold X/N/Z/V/C, and 21 holds the next dispatch target. That target can
differ from the current guest PC.

Run `cargo test -p tiny_m68k` to exercise the wire round trip, stack operations,
traps and memory bounds.

## Browser debugger

This debugger uses Tape wire 0.7. Rebuild tapes from their inputs with the
pinned translator before loading them. Use `feat/mac-dispatch` to produce
wire 0.6 tapes for the earlier VM.

Load a freshly translated tape in Debug. **Step Line** advances one 68k
instruction and **Step Instruction** advances one Tape instruction. The
register panel shows the 68k PC, registers, flags and dispatch target.
Step Over and Step Out follow Tape activations, which can represent chunks
of translated code rather than complete 68k subroutines.

To set an address breakpoint through the JavaScript API, use a mapped address
from your program. For example, on a tape whose first segment starts at
`0x10000` and needs no external host calls you can run

```js
const session = DebugSession.from_tape(bytes)
session.toggle_guest_breakpoint(0x10000)
const paused = session.continue_run()
console.log(paused.guest_pc, paused.registers)
```

A breakpoint fires on entry to the translated instruction, including a loop
back to itself. `guest_pc` is absent during synthetic dispatch.
`source_line` stays zero on machine code.

## Checking a host bundle

The web app checks reachable imports before invoking the host initializer.
A bundle can declare integer signatures alongside its functions, for example
`signatures: { Mac_InitFonts: { args: 4, results: 1 } }`. The context parameter
is implicit. Exact names take precedence over names without a `#` suffix.
Existing JS functions without declarations and fallback handlers still run.

Use `window.tinyVM.checkImports(bytes)` for a report without running the tape.
Each entry includes a symbol, expected signature, use count and first location
when available. Missing and incompatible imports block startup if used.
An untyped function or deferred fallback still needs runtime checking.
Rust callers of the host-aware WASM entry points can pass `None` for the new
last argument to retain late binding.

## Inspecting the browser session

`window.tinyVM.macRegisters()` snapshots the paused or live machine as a plain
object. Read `pc` for the instruction and `NEXT_PC` for the dispatch target.
Unavailable values are undefined. In Debug, set or clear an address with
`window.tinyVM.toggleGuestBreakpoint(0x10000)` and press Continue.

`window.tinyVM.readBytes(address, length)` copies raw RAM in either session.
The range must fit inside `memorySize`. This view shows physical bytes before
guest address translation. Typed writes remain live-session operations.
The Rust WASM wrapper for `read_bytes` now accepts a floating-point length
to reject invalid JavaScript values before integer conversion.
