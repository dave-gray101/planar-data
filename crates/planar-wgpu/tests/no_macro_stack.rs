//! `planar-wgpu` builds no derive: building it alone pulls in none of the planar derive's crates.
//!
//! A workspace crate inherits `planar-data` with its defaults off, and `planar-data`'s default is the derive; a change to either would make every
//! user of the GPU layer build the derive's code generation for nothing. This asks `cargo tree` for what building `planar-wgpu` alone builds (a
//! build of one package unifies features among its own dependencies only; `cargo metadata` of a workspace would unify across its members and find
//! the derive, which some other member turns on).

#![expect(clippy::expect_used, reason = "an integration test: a failed expectation is what it is for")]

use std::process::Command;

/// The crates `cargo tree -p package -e normal` lists, one name each.
fn tree(package: &str) -> Vec<String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let output = Command::new(cargo)
        .args(["tree", "--offline", "-e", "normal", "--prefix", "none", "-p", package])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("cargo tree runs");
    assert!(output.status.success(), "cargo tree failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).lines().filter_map(|line| line.split_whitespace().next().map(str::to_owned)).collect()
}

#[test]
fn the_gpu_layer_builds_no_derive() {
    let built = tree("planar-wgpu");
    let found: Vec<&String> = built.iter().filter(|name| name.starts_with("planar-data-")).collect();
    assert!(found.is_empty(), "planar-wgpu builds the derive: {found:?}");
    // nor serde, which `planar-data`'s `serde` feature (off here) brings
    assert!(!built.iter().any(|name| name == "serde"), "planar-wgpu builds serde: {built:?}");
}

/// The check is not vacuous: the pure crate, with its default features, does build the derive.
#[test]
fn the_check_sees_the_derive_where_it_is_on() {
    let built = tree("planar-data");
    assert!(built.iter().any(|name| name == "planar-data-macros"), "found {built:?}");
}
