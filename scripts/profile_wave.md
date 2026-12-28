# Profile the bundled Wave tape

From the repository root, with Node 22.2+ and wasm-pack installed, run

```sh
wasm-pack build tiny_wasm --release --target nodejs --out-dir ../target/node --no-opt -- --locked
node scripts/profile_wave.mjs > wave.json
```

The script runs the original tape and JavaScript host in Node with a seeded
random stream, 60 Hz virtual clock and scripted mouse. Each of 360 animation
ticks has the web UI's 150,000 instruction budget. State 0 includes startup
and menus. State 1 is gameplay. The last observed state during button or tick
polling labels each sample.

One warmup, five timing runs and one separate trace must agree on the CRC of
all RGBA frames, state transitions and JavaScript callback counts. Compare
`evidence` across builds before comparing times. `step` includes the callback
and JS bridge. `callback` measures the body of the JavaScript host functions.
`blit` includes converting and copying pixels to JS. No DOM painting or audio
device work is included. Timings include measurement overhead.

Counts come from one traced run. Branches are jumps and conditional or table
branches. Loads and stores are subsets of imports. Counts measure frequency,
not time spent inside a particular operation.

On Apple silicon with Node 26.15.1, release Wasm and wasm-bindgen 0.2.131,
the first gameplay sample was tick 154. The remaining 206 samples recorded
1,644,032 instructions, 121,217 branches, 227,713 loads and 76,905 stores.
The median gameplay blit dropped from 199 to 42 µs with byte-at-a-time
monochrome expansion. The median VM slice including callbacks measured
152 and 157 µs respectively. Both runs produced tape CRC 710662905 and
frame stream CRC 2521934618. These timings depend on the machine.
