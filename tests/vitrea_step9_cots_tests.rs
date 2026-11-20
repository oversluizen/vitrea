//! Normative COTS Tests for Parameterized Non-Linear Bevel Refraction, Bipolar Anisotropic Rim Glare,
//! Exponential SDF Attenuation & CIE D65 LCH Colorimetry (`REQ-VITREA-06`).

use glam::vec2;
use vitrea::{
    anisotropic_bipolar_rim_glare, cie_lch_to_srgb, compose_dielectric_lch_pixel,
    evaluate_glass_surface_sample, exponential_sdf_attenuation, refract_bevel_chromatic_rgb,
    snell_bevel_edge_factor, srgb_to_cie_lch, LiquidGlassOpticalParams, SdfSample2d,
};

#[test]
fn tc_bevel_refraction_vanishes_on_plateau_and_peaks_at_rim() {
    let params = LiquidGlassOpticalParams {
        bevel_width_pt: 16.0,
        ior_glass: 1.50,
        ..Default::default()
    };

    // 1. Exterior (d > 0) and interior plateau (d <= -bevel_width_pt) must return identically (0.0, 0.0)
    assert_eq!(snell_bevel_edge_factor(2.0, &params), (0.0, 0.0));
    assert_eq!(
        snell_bevel_edge_factor(-params.bevel_width_pt, &params),
        (0.0, 0.0)
    );
    assert_eq!(snell_bevel_edge_factor(-24.0, &params), (0.0, 0.0));

    // 2. Maximal at outer rim (d_in -> 0) and strictly decreasing inward across the bevel
    let (f_rim, theta_rim) = snell_bevel_edge_factor(-0.01, &params);
    let (f_mid, theta_mid) = snell_bevel_edge_factor(-4.0, &params);
    let (f_inner, theta_inner) = snell_bevel_edge_factor(-12.0, &params);

    assert!(
        f_rim > f_mid && f_mid > f_inner && f_inner > 0.0,
        "Non-linear Snellius edge factor must decrease monotonically from rim to plateau (rim={f_rim}, mid={f_mid}, inner={f_inner})"
    );
    assert!(
        theta_rim > theta_mid && theta_mid > theta_inner && theta_inner > 0.0,
        "Incident angle theta_I must decrease monotonically from rim to plateau"
    );

    // 3. Chromatic dispersion at rim vs zero displacement on interior plateau
    let pt = vec2(200.0, 150.0);
    let rim_sample = SdfSample2d {
        distance: -1.0,
        gradient: vec2(1.0, 0.0),
    };
    let ([p_0, p_1, p_2], f_edge, h_blur) = refract_bevel_chromatic_rgb(pt, rim_sample, &params);
    assert!(f_edge > 0.45, "Rim f_edge must be strong, got {f_edge}");
    assert!(
        (h_blur - (1.0f32 / 16.0).sqrt()).abs() < 1e-4,
        "h_blur must follow blur_transition_exponent, got {h_blur}"
    );
    let s0 = (p_0 - pt).length();
    let s1 = (p_1 - pt).length();
    let s2 = (p_2 - pt).length();
    assert!(
        ((s0 - s1).abs() / s1 - 0.14).abs() < 1e-4 && ((s2 - s1).abs() / s1 - 0.14).abs() < 1e-4,
        "Chromatic channels must exhibit parameterized 14% dispersion around reference channel (s0={s0}, s1={s1}, s2={s2})"
    );

    let plateau_sample = SdfSample2d {
        distance: -20.0,
        gradient: vec2(1.0, 0.0),
    };
    let ([c_0, c_1, c_2], f_plat, h_plat) =
        refract_bevel_chromatic_rgb(pt, plateau_sample, &params);
    assert_eq!(f_plat, 0.0);
    assert!((h_plat - 1.0).abs() < 1e-5);
    assert!((c_0 - pt).length() < 1e-5 && (c_1 - pt).length() < 1e-5 && (c_2 - pt).length() < 1e-5);
}

#[test]
fn tc_bipolar_glare_produces_primary_and_opposite_caustic_lobes() {
    let params = LiquidGlassOpticalParams {
        bevel_width_pt: 16.0,
        glare_opposite_lobe_ratio: 0.80,
        ..Default::default()
    };

    let s2 = std::f32::consts::FRAC_1_SQRT_2;
    let primary_sample = SdfSample2d {
        distance: -0.5,
        gradient: vec2(-s2, s2), // 135 deg
    };
    let opposite_sample = SdfSample2d {
        distance: -0.5,
        gradient: vec2(s2, -s2), // 315 deg
    };
    let orthogonal_sample = SdfSample2d {
        distance: -0.5,
        gradient: vec2(s2, s2), // 45 deg (trough between lobes)
    };

    let (f_fres_p, f_glare_p) = anisotropic_bipolar_rim_glare(primary_sample, &params, None);
    let (f_fres_o, f_glare_o) = anisotropic_bipolar_rim_glare(opposite_sample, &params, None);
    let (_f_fres_t, f_glare_t) = anisotropic_bipolar_rim_glare(orthogonal_sample, &params, None);

    assert!(
        f_fres_p > 0.7 && f_fres_o > 0.7 && f_glare_p > f_glare_t + 0.35 && f_glare_o > f_glare_t + 0.25,
        "Both primary (135 deg) and opposite caustic (315 deg) rims must produce distinct local maxima over orthogonal trough (primary={f_glare_p}, opposite={f_glare_o}, trough={f_glare_t})"
    );

    // Decreasing glare_opposite_lobe_ratio must proportionally attenuate the opposite caustic lobe while preserving the primary lobe
    let mut low_opp_params = params;
    low_opp_params.glare_opposite_lobe_ratio = 0.10;
    let (_, f_glare_p_low) = anisotropic_bipolar_rim_glare(primary_sample, &low_opp_params, None);
    let (_, f_glare_o_low) = anisotropic_bipolar_rim_glare(opposite_sample, &low_opp_params, None);
    assert!((f_glare_p - f_glare_p_low).abs() < 1e-5);
    assert!(f_glare_o > f_glare_o_low + 0.20);
}

#[test]
fn tc_cie_lch_roundtrip_and_dielectric_pixel_composition() {
    for sample_rgb in [
        [0.12f32, 0.45, 0.88],
        [0.92, 0.28, 0.19],
        [0.25, 0.78, 0.42],
        [0.50, 0.50, 0.50],
        [0.95, 0.92, 0.85],
    ] {
        let lch = srgb_to_cie_lch(sample_rgb);
        let rt = cie_lch_to_srgb(lch);
        for ch in 0..3 {
            assert!(
                (sample_rgb[ch] - rt[ch]).abs() < 1e-3,
                "CIE D65 LCH round-trip failed for {sample_rgb:?} -> {lch:?} -> {rt:?}"
            );
        }
    }

    let params = LiquidGlassOpticalParams::default();
    let s2 = std::f32::consts::FRAC_1_SQRT_2;
    let opposite_sdf = SdfSample2d {
        distance: -0.5,
        gradient: vec2(s2, -s2),
    };
    let surface =
        evaluate_glass_surface_sample(vec2(100.0, 100.0), opposite_sdf, &params, None, 72.0);
    assert!(
        surface.edge_refraction_factor > 0.3
            && surface.fresnel_rim_factor > 0.5
            && surface.bipolar_glare_factor > 0.3,
        "GlassSurfaceSample must populate parameterized edge_refraction_factor, fresnel_rim_factor, and bipolar_glare_factor: {surface:?}"
    );

    let base_sharp = [0.28f32, 0.36, 0.44];
    let base_blur = [0.30f32, 0.38, 0.46];
    let tint = [1.0f32, 1.0, 1.0, 0.05];
    let px_no_glare =
        compose_dielectric_lch_pixel(base_sharp, base_blur, tint, &surface, &params, 0.0, 0.0);
    let px_caustic =
        compose_dielectric_lch_pixel(base_sharp, base_blur, tint, &surface, &params, 0.4, 0.25);
    let lch_base = srgb_to_cie_lch([px_no_glare[0], px_no_glare[1], px_no_glare[2]]);
    let lch_caustic = srgb_to_cie_lch([px_caustic[0], px_caustic[1], px_caustic[2]]);
    assert!(
        lch_caustic[0] > lch_base[0] + 6.0 && lch_caustic[1] > lch_base[1] + 1.5,
        "compose_dielectric_lch_pixel must increase both CIE Lightness and CIE Chroma at the opposite caustic rim (base={lch_base:?}, caustic={lch_caustic:?})"
    );

    let sh_near = exponential_sdf_attenuation(1.0, &params, 0.5);
    let sh_far = exponential_sdf_attenuation(25.0, &params, 0.5);
    assert!(sh_near > sh_far && sh_far > 0.0);
}

#[test]
fn tc_vitrea_07_energy_efficient_fast_paths_and_compact_codebase_budget() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(
        !manifest_dir.join("src/optics_step9.rs").exists(),
        "REQ-VITREA-07.1 violation: optics must be unified in src/optics.rs without extra file split"
    );

    let count_esloc = |src: &str| -> usize {
        src.lines()
            .map(str::trim)
            .filter(|l| {
                !l.is_empty()
                    && !l.starts_with("//")
                    && !l.starts_with('#')
                    && !matches!(*l, "{" | "}" | "};" | "});" | "];" | ")" | ");")
            })
            .count()
    };
    let files = [
        ("src/lib.rs", include_str!("../src/lib.rs")),
        ("src/sdf.rs", include_str!("../src/sdf.rs")),
        ("src/optics.rs", include_str!("../src/optics.rs")),
        ("src/kinematics.rs", include_str!("../src/kinematics.rs")),
    ];
    let total_src_esloc: usize = files.iter().map(|(_, s)| count_esloc(s)).sum();
    assert!(
        total_src_esloc < 560,
        "REQ-VITREA-07.2 violation: total production src/ eSLOC across all 4 modules must be < 560, got {total_src_esloc}"
    );

    // Prove exact mathematical equivalence (< 1e-6) against unoptimized textbook reference formulas
    let params = LiquidGlassOpticalParams {
        bevel_width_pt: 16.0,
        ior_glass: 1.50,
        ..Default::default()
    };
    for d in [-0.25f32, -1.5, -4.0, -8.0, -14.5] {
        let (f_opt, theta_opt) = snell_bevel_edge_factor(d, &params);
        let x_r = (1.0 - (-d) / params.bevel_width_pt).clamp(0.0, 1.0);
        let theta_ref = x_r.powf(params.bevel_angle_exponent).asin();
        let theta_t_ref = (theta_ref.sin() / params.ior_glass).asin();
        let f_ref = (-(theta_t_ref - theta_ref).tan()).max(0.0);
        assert!(
            (f_opt - f_ref).abs() < 1e-6 && (theta_opt - theta_ref).abs() < 1e-6,
            "Snellius identity must be 100% mathematically equivalent to textbook formula (opt={f_opt}, ref={f_ref})"
        );
    }
}
