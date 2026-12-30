//! Check the JavaScript host surface without invoking bundle code.

use crate::debug::{guest_pc, is_mac};
use execution_tape::host_binding::ImportErrorKind;
use execution_tape::host_catalog::HostSpec;
use execution_tape::program::{Program, ValueType::I64};
use execution_tape::verifier::{VerifiedProgram, verify_program_owned};
use std::collections::{BTreeMap, BTreeSet};
use wasm_bindgen::prelude::*;

/// A bundle's exported functions and optional integer signatures.
#[wasm_bindgen]
#[derive(Default)]
pub struct TapeHostCatalog {
    functions: BTreeMap<String, Option<(u16, bool)>>,
    fallback: bool,
}

/// One import needing attention, with its first reachable use if present.
#[wasm_bindgen(getter_with_clone)]
pub struct HostIssue {
    pub symbol: String,
    pub kind: String,
    pub expected: String,
    pub sites: usize,
    pub function: Option<u32>,
    pub pc: Option<u32>,
    pub guest_pc: Option<u32>,
}

#[wasm_bindgen]
impl TapeHostCatalog {
    /// Set fallback when the bundle can resolve arbitrary names at call time.
    #[wasm_bindgen(constructor)]
    pub fn new(fallback: bool) -> Self {
        Self {
            fallback,
            ..Self::default()
        }
    }

    /// Omit arity for a legacy function with no declared signature.
    pub fn declare(&mut self, name: String, arity: Option<u16>, returns_value: bool) {
        self.functions
            .insert(name, arity.map(|n| (n, returns_value)));
    }

    /// List all missing, mismatched, untyped or deferred imports in tape order.
    pub fn check(&self, bytes: &[u8]) -> Result<Vec<HostIssue>, JsValue> {
        let p = Program::decode(bytes).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let verified = verify_program_owned(p, &Default::default())
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(self.issues(&verified))
    }
}

impl TapeHostCatalog {
    fn lookup(&self, name: &str) -> Option<&Option<(u16, bool)>> {
        self.functions.get(name).or_else(|| {
            let (base, _) = name.split_once('#')?;
            self.functions.get(base).filter(|_| !base.is_empty())
        })
    }

    fn issues(&self, verified: &VerifiedProgram) -> Vec<HostIssue> {
        let p = verified.program();
        let mut catalog =
            tiny_c::runtime::build_host_functions::<std::io::Empty, Vec<u8>>().catalog();
        // DynamicCHost always handles built-ins before it calls the bundle.
        let native: BTreeSet<String> = catalog.iter().map(|s| s.symbol.to_string()).collect();
        let mut seen = BTreeSet::new();
        for import in &p.host_sigs {
            let name = p.symbol_str(import.symbol).expect("verified symbol");
            if !native.contains(name)
                && seen.insert(name)
                && let Some(Some((count, returns))) = self.lookup(name)
            {
                catalog.push(HostSpec::new(
                    name,
                    &vec![I64; usize::from(*count)],
                    &[I64][..usize::from(*returns)],
                ));
            }
        }
        let Err(errors) = verified.check_host_catalog(&catalog, |_| Ok::<(), &str>(())) else {
            return Vec::new();
        };
        let mac = is_mac(p);
        errors
            .imports
            .into_iter()
            .map(|error| {
                let sig = &error.expected;
                let supported =
                    sig.rets.len() <= 1 && sig.args.iter().chain(&sig.rets).all(|ty| *ty == I64);
                let kind = if error.kind == ImportErrorKind::SignatureMismatch || !supported {
                    "signature"
                } else if self.lookup(&error.symbol).is_some() {
                    "untyped"
                } else if self.fallback {
                    "deferred"
                } else {
                    "missing"
                };
                let first = error.sites.first();
                HostIssue {
                    symbol: error.symbol.into(),
                    kind: kind.into(),
                    expected: format!("{:?} -> {:?}", sig.args, sig.rets),
                    sites: error.sites.len(),
                    function: first.map(|loc| loc.func.0),
                    pc: first.map(|loc| loc.pc.0),
                    guest_pc: first
                        .filter(|_| mac)
                        .and_then(|loc| guest_pc(verified, (loc.func.0, loc.pc.0), false)),
                }
            })
            .collect()
    }

    pub(crate) fn validate(&self, verified: &VerifiedProgram) -> Result<(), String> {
        for issue in self.issues(verified) {
            if issue.sites == 0 || matches!(issue.kind.as_str(), "deferred" | "untyped") {
                continue;
            }
            let guest = issue
                .guest_pc
                .map(|pc| format!(" (68k 0x{pc:08X})"))
                .unwrap_or_default();
            return Err(format!(
                "{} import {} at f{}+{}{} expects {}",
                issue.kind,
                issue.symbol,
                issue.function.unwrap(),
                issue.pc.unwrap(),
                guest,
                issue.expected
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_name_overrides_base_name() {
        let mut host = TapeHostCatalog::default();
        host.declare("op".into(), Some(2), true);
        assert_eq!(host.lookup("op#2"), Some(&Some((2, true))));
        host.declare("op#2".into(), None, false);
        assert_eq!(host.lookup("op#2"), Some(&None));
    }
}
