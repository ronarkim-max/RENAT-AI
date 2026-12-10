//! RENAT core (Rust). First slice of the Python → Rust migration:
//! canonical encodings and content hashes shared by every record, and FC-02 T1 data selection.
//! Parity with the Python implementation is tested in `tests/test_rust_parity.py`.

pub mod canon;
pub mod rft;
pub mod sandbox;
pub mod plan;
pub mod invent;
pub mod lawcheck;

use sha2::{Digest, Sha256};

pub fn sha256_hex(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

/// Python `genesis.util.sha256_obj`.
pub fn sha256_obj(v: &serde_json::Value) -> Result<String, canon::CanonError> {
    Ok(sha256_hex(canon::genesis(v)?.as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::canon::*;
    use std::fs;
    use std::path::Path;

    #[test]
    fn rfc8785_vectors() {
        let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/lce-01/vectors/rfc8785");
        let mut n = 0;
        for e in fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            let name = p.file_name().unwrap().to_str().unwrap().to_string();
            if let Some(stem) = name.strip_suffix(".input.json") {
                let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&p).unwrap()).unwrap();
                let want = fs::read(d.join(format!("{stem}.output.json"))).unwrap();
                assert_eq!(jcs(&v).unwrap().as_bytes(), want.as_slice(), "vector {stem}");
                n += 1;
            }
        }
        assert_eq!(n, 6);
    }

    #[test]
    fn python_float_repr() {
        for (f, s) in [(0.1, "0.1"), (100.0, "100.0"), (1e-5, "1e-05"), (1e16, "1e+16"), (1.5e16, "1.5e+16"),
                       (123456789012345.6, "123456789012345.6"), (0.0001, "0.0001"), (-0.0, "-0.0"), (2.5e-7, "2.5e-07")] {
            assert_eq!(py_float_repr(f).unwrap(), s);
        }
        assert!(py_float_repr(f64::NAN).is_err());
    }
}
