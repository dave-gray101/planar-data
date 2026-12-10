//! `#[derive(Planar)]` and `#[derive(Packed)]`, for the `planar-data` crate (use them through it).
//!
//! `#[derive(Planar)]` on a packed struct generates `Planar{Name}`: one `SharedPlane` for each field, the conversions to and from the packed
//! elements, `from_planes`, a builder, a writer for each plane, and its resizer. `#[planar(serde)]` also derives `serde::Serialize` and
//! `serde::Deserialize` on it, leaving its bookkeeping out of the serialized form.

mod generate;

use generate::Options;
use proc_macro::TokenStream;
use syn::DeriveInput;

/// Generates `Planar{Name}`, the planar form of a struct with named fields: see the `planar-data` crate.
///
/// The struct must not be generic, and each field's type must be `bytemuck::NoUninit` (plain data with no padding), which also makes it `Copy`.
#[proc_macro_derive(Planar, attributes(planar))]
pub fn planar(input: TokenStream) -> TokenStream {
    planar_impl(input.into()).into()
}

/// Implements `planar_data::Packed` (the size of each field) for a struct with named fields.
#[proc_macro_derive(Packed)]
pub fn packed(input: TokenStream) -> TokenStream {
    packed_impl(input.into()).into()
}

// The two derives on `proc_macro2` tokens, which a test can call (`proc_macro` itself works only inside rustc).

fn planar_impl(input: proc_macro2::TokenStream) -> proc_macro2::TokenStream {
    let input = match syn::parse2::<DeriveInput>(input) {
        Ok(input) => input,
        Err(error) => return error.to_compile_error(),
    };
    let mut options = Options { rayon: cfg!(feature = "rayon"), ..Options::default() };
    for attribute in input.attrs.iter().filter(|attribute| attribute.path().is_ident("planar")) {
        let parsed = attribute.parse_nested_meta(|meta| {
            if meta.path.is_ident("serde") {
                options.serde = true;
                Ok(())
            } else {
                Err(meta.error("unknown planar option (the options are `serde`)"))
            }
        });
        if let Err(error) = parsed {
            return error.to_compile_error();
        }
    }
    generate::planar(&input, options).unwrap_or_else(|error| error.to_compile_error())
}

fn packed_impl(input: proc_macro2::TokenStream) -> proc_macro2::TokenStream {
    match syn::parse2::<DeriveInput>(input) {
        Ok(input) => generate::packed(&input).unwrap_or_else(|error| error.to_compile_error()),
        Err(error) => error.to_compile_error(),
    }
}

/// Coverage: a proc macro runs inside rustc, where a coverage tool does not see it. These tests run the same code on the source files that use the derives
/// (the crate's own `fixtures`, and the tests of `planar-data`), with [`runtime_macros`], so that `cargo coverage` measures it.
#[cfg(test)]
mod tests {
    use std::{fs::File, path::PathBuf};

    use runtime_macros::emulate_derive_macro_expansion;

    use super::{packed_impl, planar_impl};

    type Derive = fn(proc_macro2::TokenStream) -> proc_macro2::TokenStream;

    fn expand(relative: &str) {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative);
        let file = File::open(&path).unwrap_or_else(|e| panic!("cannot open {}: {e}", path.display()));
        let derives: [(&str, Derive); 2] = [("Planar", planar_impl), ("Packed", packed_impl)];
        emulate_derive_macro_expansion(file, &derives).unwrap_or_else(|e| panic!("{}: {e:?}", path.display()));
    }

    #[test]
    fn the_derives_expand_on_the_planar_data_tests() {
        expand("../planar-data/tests/derive.rs");
    }

    #[test]
    fn the_derives_expand_on_every_fixture() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let mut seen = 0;
        for entry in std::fs::read_dir(&dir).expect("the fixtures directory") {
            let path = entry.expect("an entry").path();
            if path.extension().is_some_and(|e| e == "rs") {
                expand(&format!("fixtures/{}", path.file_name().expect("a name").to_string_lossy()));
                seen += 1;
            }
        }
        assert!(seen >= 2, "the fixtures are there");
    }

    /// What the derives answer for input they refuse: an error as tokens, naming the problem.
    #[test]
    fn a_refused_input_is_a_compile_error_as_tokens() {
        let error = |t: proc_macro2::TokenStream| t.to_string();
        let enum_input = || "enum E { A }".parse().expect("tokens");
        assert!(error(super::planar_impl(enum_input())).contains("compile_error"));
        assert!(error(super::packed_impl(enum_input())).contains("compile_error"));
        let unknown = "#[planar(speed)] struct S { a: u32 }".parse().expect("tokens");
        assert!(error(super::planar_impl(unknown)).contains("unknown planar option"));
        assert!(error(super::planar_impl("not rust at all {".parse().unwrap_or_default())).contains("compile_error"));
        assert!(error(super::packed_impl("not rust at all {".parse().unwrap_or_default())).contains("compile_error"));
    }
}
