//! GL-1015 Architecture & MC-Purity Guard Tests for `vitrea`.

#[test]
fn tc_vitrea_arch_01_mc_purity_and_zero_ui_bloat() {
    let cargo_toml = include_str!("../Cargo.toml");
    for forbidden_dep in ["egui", "winit", "kurbo", "lyon_tessellation"] {
        assert!(
            !cargo_toml.contains(forbidden_dep),
            "REQ-VITREA-00.1 violation: Cargo.toml must not depend on `{forbidden_dep}`"
        );
    }

    for (name, src) in [
        ("src/lib.rs", include_str!("../src/lib.rs")),
        ("src/sdf.rs", include_str!("../src/sdf.rs")),
        ("src/optics.rs", include_str!("../src/optics.rs")),
        (
            "src/optics_step9.rs",
            include_str!("../src/optics_step9.rs"),
        ),
        ("src/kinematics.rs", include_str!("../src/kinematics.rs")),
    ] {
        for forbidden_symbol in [
            "RosetteOpticalScene",
            "RosetteCushionSpec",
            "render_rosette_liquid_glass_rgba",
            "is_light_mode",
            "0.895",
            "0.215",
            "0.955",
        ] {
            assert!(
                !src.contains(forbidden_symbol),
                "REQ-VITREA-00.1 MC Purity violation: `{name}` contains forbidden UI symbol `{forbidden_symbol}`"
            );
        }
    }
}
