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
