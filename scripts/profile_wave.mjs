// Run from the workspace root with Node 22+ after building the nodejs package.
// Time untraced slices first. Check their outputs against a separate trace run.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { hrtime } from 'node:process'
import { crc32 } from 'node:zlib'
import host from '../web/src/public/hosts/wave15_mac.host.js'

const { TapeSession } = createRequire(import.meta.url)('../target/node/tiny_wasm.js')
const tape = readFileSync(new URL('../web/src/public/tapes/wave15.tape', import.meta.url))
const counters = ['instructions', 'branches', 'imports', 'loads', 'stores']
const ticks = 360
const budget = 150_000
let frame, seed
// The host reads these globals. Use a separate monotonic clock for measurement.
globalThis.performance = { now: () => frame * 1000 / 60 }
Math.random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296

function run(trace) {
  frame = 0
  seed = 42
  const calls = {}, transitions = {}, rows = []
  let state = 0, stateAddr, previous, checksum = 0, callbackNs
  function init(ctx) {
    host.init(ctx)
    stateAddr = ctx.global_addr('g_game_state')
    assert.ok(stateAddr)
  }
  function dispatch(ctx, name, args) {
    const fn = host.functions[name] ?? host.functions[name.split('#')[0]]
    assert.ok(fn, name)
    calls[name] = (calls[name] ?? 0) + 1
    const start = hrtime.bigint()
    const result = fn(ctx, ...args) ?? 0
    callbackNs += Number(hrtime.bigint() - start)
    if (name.startsWith('Mac_Button') || name.startsWith('Mac_TickCount')) {
      state = ctx.read_u8(stateAddr)
    }
    return result
  }
  const session = new TapeSession(tape, init, dispatch)
  try {
    for (; frame < ticks; frame++) {
      session.set_mouse(256 + Math.round(100 * Math.sin(frame / 30)), 200,
        frame % 60 >= 20 && frame % 60 < 25)
      callbackNs = 0
      if (trace) session.start_profile()
      const start = hrtime.bigint()
      const alive = session.step_frame(budget)
      const end = hrtime.bigint()
      const pixels = session.blit_rgba()
      const done = hrtime.bigint()
      if (!alive) throw Error(session.error || session.value)
      assert.equal(pixels.length, 512 * 342 * 4)
      if (state !== previous) transitions[frame] = previous = state
      const row = { state, step: Number(end - start), blit: Number(done - end), callback: callbackNs }
      if (trace) {
        const profile = session.finish_profile()
        for (const key of counters) row[key] = Number(profile[key])
        profile.free()
      }
      rows.push(row)
      checksum = crc32(pixels, checksum)
    }
    assert.ok(rows.some(r => r.state === 1), 'never reached gameplay')
    return { evidence: { checksum, transitions, calls }, rows }
  } finally {
    session.free()
  }
}

const { evidence } = run(false) // warm up
const timings = []
function checked(trace) {
  const result = run(trace)
  assert.deepEqual(result.evidence, evidence)
  return result.rows
}
for (let i = 0; i < 5; i++) timings.push(...checked(false))
const traced = checked(true)
const phases = {}
for (const state of new Set(traced.map(r => r.state))) {
  const samples = timings.filter(r => r.state === state)
  const events = traced.filter(r => r.state === state)
  const phase = { frames: events.length, time_us: {}, counts: {} }
  for (const key of ['step', 'callback', 'blit']) {
    const xs = samples.map(r => r[key] / 1000).sort((a, b) => a - b)
    phase.time_us[key] = { p50: xs[Math.floor(xs.length / 2)], p95: xs[Math.floor(xs.length * 0.95)] }
  }
  for (const key of counters) phase.counts[key] = events.reduce((n, r) => n + r[key], 0)
  phases[state] = phase
}
console.log(JSON.stringify({ node: process.version, tape_crc32: crc32(tape), ticks, budget,
  repetitions: 5, evidence, phases }, null, 2))
