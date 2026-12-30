use execution_tape::vm::{Limits, Trap, Vm};
use std::collections::HashMap;
use std::io;
use std::sync::Arc;
use tiny_c::runtime::{CHostState, DynamicCHost, extract_data_segment, find_entry_func};
use tiny_m68k::translator::{CodeSegment, Mac68kImage, translate_image};

fn translate(code: &[u8]) -> tiny_m68k::translator::TranslatedM68k {
    let img = Mac68kImage {
        name: "test68k".into(),
        entry_point: 0x10000,
        a5_addr: 0x20000,
        below_a5: 0x100,
        a5_above: vec![0u8; 0x40],
        segments: vec![CodeSegment {
            id: 1,
            name: "CODE_1".into(),
            base: 0x10000,
            bytes: code.to_vec(),
        }],
        jt_targets: vec![],
        glue_wrappers: HashMap::new(),
        named_addrs: HashMap::new(),
    };
    translate_image(&img).expect("translate succeeds")
}

fn run_m68k_bytes(code: &[u8]) -> Result<i64, Trap> {
    let tr = translate(code);
    // Round-trip encode/decode the binary .tape just like the web UI!
    let encoded = tr.program.encode();
    let decoded = execution_tape::program::Program::decode(&encoded).expect("decode tape");
    let verified = execution_tape::verifier::verify_program_owned(
        decoded,
        &execution_tape::verifier::VerifyConfig::default(),
    )
    .expect("verify tape");
    assert!(
        verified
            .functions()
            .flat_map(|function| function.instructions())
            .any(|i| i.span.is_some_and(|span| span.get() == 0x10001))
    );
    let data = extract_data_segment(verified.program());
    let entry = find_entry_func(verified.program());
    let state = CHostState::new(io::empty(), Vec::<u8>::new(), &data);
    let mut vm = execution_tape::vm::Vm::new(DynamicCHost::new(state), Limits::default());
    let unit = vm.install(Arc::new(verified)).expect("install");
    match vm.run(
        execution_tape::value::FuncRef::new(unit, entry),
        &[],
        execution_tape::trace::TraceMask::NONE,
        None,
    ) {
        Ok(rets) => match rets.first() {
            Some(execution_tape::value::Value::I64(n)) => Ok(*n),
            _ => Ok(0),
        },
        Err(ti) => Err(ti.trap),
    }
}

#[test]
fn m68k_sum_loop_and_subroutine_call() {
    // 0x10000: BSR.S +12 (0x1000E)       ; call sum_to_n(D1=10) -> D0=55
    // 0x10002: MOVEQ #10, D1             ; wait: put MOVEQ BEFORE BSR!
    // Let's write:
    //   0x10000: 720A       MOVEQ #10, D1
    //   0x10002: 6102       BSR.S +2 (0x10006)
    //   0x10004: 4E75       RTS             ; returns D0 to main!
    //   0x10006: 7000       MOVEQ #0, D0
    //   0x10008: D081       ADD.L D1, D0
    //   0x1000A: 5381       SUBQ.L #1, D1
    //   0x1000C: 66FA       BNE.S -6 (0x10008)
    //   0x1000E: 4E75       RTS
    let code: [u8; 16] = [
        0x72, 0x0A, 0x61, 0x02, 0x4E, 0x75, 0x70, 0x00, 0xD0, 0x81, 0x53, 0x81, 0x66, 0xFA, 0x4E,
        0x75,
    ];
    let res = run_m68k_bytes(&code).expect("runs cleanly");
    assert_eq!(res, 55);
}

#[test]
fn m68k_aline_mac_trap_lowers_to_named_host_call() {
    //   0x10000: A8FE  _InitFonts
    //   0x10002: 4E75  RTS
    let code: [u8; 4] = [0xA8, 0xFE, 0x4E, 0x75];
    let err = run_m68k_bytes(&code).unwrap_err();
    match err {
        Trap::HostCallFailed { symbol, .. } => assert_eq!(symbol.as_ref(), "Mac_InitFonts"),
        other => panic!("expected HostCallFailed(Mac_InitFonts), got {other:?}"),
    }
}

#[test]
fn literal_trap_and_dynamic_os_call_have_distinct_imports() {
    // A literal A0FF followed by the Consulair OSCall helper.
    let tr = translate(&[
        0xa0, 0xff, 0x41, 0xfa, 0, 6, 0x30, 0x82, 0x20, 0x40, 0, 0, 0x4e, 0x75,
    ]);
    let sites = tr.verified.host_call_sites();
    let names: Vec<_> = sites
        .iter()
        .map(|site| site.symbol())
        .filter(|s| s.starts_with("Mac_"))
        .collect();
    assert_eq!(names, ["Mac_Trap_A0FF", "Mac_DynamicOSCall"]);
}

#[test]
fn unmapped_jumps_neither_finish_nor_spin() {
    use tiny_m68k::translator::TRAP_UNMAPPED_PC;
    // MOVEA.L #address,A0 then JMP (A0). Target an odd address,
    // an extension word, and the first byte beyond the chunk.
    for offset in [1, 2, 8] {
        let code = [0x20, 0x7c, 0, 1, 0, offset, 0x4e, 0xd0];
        let result = run_m68k_bytes(&code);
        assert!(
            matches!(result, Err(Trap::TrapCode(TRAP_UNMAPPED_PC))),
            "offset {offset}: {result:?}"
        );
    }
    // Zero still means normal completion, preserving D0.
    assert_eq!(
        run_m68k_bytes(&[0x70, 42, 0x20, 0x7c, 0, 0, 0, 0, 0x4e, 0xd0]).unwrap(),
        42
    );
}

#[test]
fn big_endian_imports_check_a_whole_range_and_zero_extend() {
    use execution_tape::{
        asm::{FunctionSig, ProgramBuilder, Reg},
        host::HostSig,
        program::ValueType::I64,
        trace::TraceMask,
        value::{FuncRef, Value},
    };
    for (width, store, load) in [
        (2, "m68k.store16be", "m68k.load16be"),
        (4, "m68k.store32be", "m68k.load32be"),
    ] {
        let mut b = ProgramBuilder::new();
        let put = b.host_sig_for(
            store,
            HostSig {
                args: vec![I64, I64],
                rets: vec![],
            },
        );
        let get = b.host_sig_for(
            load,
            HostSig {
                args: vec![I64],
                rets: vec![I64],
            },
        );
        let entry = b
            .declare_function(FunctionSig {
                arg_types: vec![I64, I64],
                ret_types: vec![I64],
            })
            .unwrap();
        let mut a = b.function_asm(entry).unwrap();
        a.host_call_sig_id(Reg::EFFECT, put, Reg::EFFECT, &[Reg(1), Reg(2)], &[])
            .host_call_sig_id(Reg::EFFECT, get, Reg::EFFECT, &[Reg(1)], &[Reg(2)])
            .ret(Reg::EFFECT, &[Reg(2)]);
        b.define_function(entry, a).unwrap();
        let program = b.build_verified().unwrap();
        let data = extract_data_segment(program.program());
        let mut state = CHostState::new(io::empty(), Vec::<u8>::new(), &data);
        state.memory = vec![0; 9];
        let mut vm = Vm::new(DynamicCHost::new(state), Limits::default());
        let f = FuncRef::new(vm.install(program).unwrap(), entry);
        let n = 0x89ab_cdef;
        let result = vm
            .run(f, &[Value::I64(5), Value::I64(n)], TraceMask::NONE, None)
            .unwrap();
        assert_eq!(result, [Value::I64(if width == 2 { 0xcdef } else { n })]);
        assert_eq!(
            &vm.host().state().memory[5..5 + width],
            &n.to_be_bytes()[8 - width..]
        );
        let before = vm.host().state().memory.clone();
        for address in [0, -1, 8, i64::MAX] {
            assert!(
                vm.run(
                    f,
                    &[Value::I64(address), Value::I64(0)],
                    TraceMask::NONE,
                    None
                )
                .is_err()
            );
            assert_eq!(vm.host().state().memory, before);
        }

        let alias = tiny_c::runtime::M68K_ZERO_ALIAS;
        vm.host_mut().state_mut().memory = vec![0x55; alias + 4];
        let result = vm
            .run(f, &[Value::I64(0), Value::I64(n)], TraceMask::NONE, None)
            .unwrap();
        assert_eq!(result, [Value::I64(if width == 2 { 0xcdef } else { n })]);
        let mem = &vm.host().state().memory;
        assert_eq!(mem[0], 0x55);
        assert_eq!(mem[alias], n.to_be_bytes()[8 - width]);
        assert_eq!(&mem[1..width], &n.to_be_bytes()[9 - width..]);
        assert_eq!(mem[alias + 1], 0x55);
    }
}

#[test]
fn translated_longwords_respect_zero_and_hardware_space() {
    // MOVEA.L #address,A0; MOVE.L #$12345678,(A0); MOVE.L (A0),D0; RTS
    for (high, expected) in [(0, 0x12345678), (0x40, 0)] {
        let code = [
            0x20, 0x7c, 0, high, 0, 0, 0x20, 0xbc, 0x12, 0x34, 0x56, 0x78, 0x20, 0x10, 0x4e, 0x75,
        ];
        assert_eq!(run_m68k_bytes(&code).unwrap(), expected);
    }
}
