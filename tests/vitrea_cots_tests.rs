//! Normative COTS Tests for `vitrea`: Universal 2D/3D SDF Gradients, Closed-Polyline Contour SDF,
//! `glam::Vec3::refract` Exact 3D Snellius Refraction, Chromatic Dispersion, Schlick-Fresnel,
//! Star-Convex Meniscus Triangulation, and Area-Preserving Droplet Jacobian ($\det J = 1$).

use glam::{vec2, vec3, Vec2};
use proptest::prelude::*;
use vitrea::{
    deform_viscous_droplet_point, dome_normal_3d_from_sdf, evaluate_glass_surface_sample,
    evaluate_schlick_fresnel_and_blinn_phong, refract_chromatic_rgb, refract_ray_snell_3d,
    sdf_annular_rounded_sector_sample, sdf_closed_polyline_sample, sdf_curved_stadium_arc_sample,
    sdf_rounded_capsule_sample, sdf_smooth_union_with_grad, tessellate_meniscus_bridge,
    GlassSurfaceSample, LiquidGlassOpticalParams, SdfSample2d,
};

#[test]
fn tc_vitrea_01_closed_polyline_letter_o_contour_sdf_and_zero_bloat_dependencies() {
    let cargo_toml = include_str!("../Cargo.toml");
    assert!(
        !cargo_toml.contains("kurbo") && !cargo_toml.contains("lyon_tessellation"),
        "REQ-016-00.1 violation: vitrea Cargo.toml must depend exclusively on glam + serde (zero kurbo/lyon_tessellation bloat)"
    );

    // Construct a 32-vertex closed oval contour centered at (100, 100) with radii (40, 40)
    let contour: Vec<Vec2> = (0..32)
        .map(|i| {
            let a = (i as f32 / 32.0) * std::f32::consts::TAU;
            vec2(100.0 + 40.0 * a.cos(), 100.0 + 40.0 * a.sin())
        })
        .collect();

    // 1. Interior point at (100, 100) must have strictly negative SDF distance
    let s_in = sdf_closed_polyline_sample(vec2(100.0, 100.0), &contour);
    assert!(
        s_in.distance < -30.0,
        "Center of closed contour must be inside (d < -30), got {}",
        s_in.distance
    );

    // 2. Exterior point at (160, 100) must have strictly positive SDF distance and outward +X gradient
    let s_out = sdf_closed_polyline_sample(vec2(160.0, 100.0), &contour);
    assert!(
        s_out.distance > 15.0,
        "Exterior point (160, 100) must have d > 15, got {}",
        s_out.distance
    );
    assert!(
        s_out.gradient.x > 0.9 && s_out.gradient.y.abs() < 0.2,
        "Gradient at +X must point right, got {:?}",
        s_out.gradient
    );

    // 3. Point near right inner rim (136, 100) converted to 3D dome normal must tilt toward +X with unit norm
    let s_rim = sdf_closed_polyline_sample(vec2(136.0, 100.0), &contour);
    let n_rim = dome_normal_3d_from_sdf(s_rim, 8.0);
    assert!(
        (n_rim.length() - 1.0).abs() < 1e-4,
        "3D dome normal must be unit length, got {n_rim:?}"
    );
    assert!(
        n_rim.x > 0.3 && n_rim.z > 0.2,
        "Rim normal at right edge must have +nx and +nz, got {n_rim:?}"
    );
}

#[test]
fn tc_vitrea_02_exact_3d_snellius_refraction_and_chromatic_dispersion() {
    let pt = vec2(120.0, 100.0);
    // 45-degree tilted normal in +X/+Z plane
    let normal = vec3(
        std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
    );
    let ior = 1.48f32;
    let refr = refract_ray_snell_3d(pt, normal, 10.0, ior);
    assert!(
        refr.x < pt.x - 1.5,
        "Snellius refraction through +X tilted dome must bend ray inward (-X), got {refr:?}"
    );

    // Verify exact Snell's law: sin(theta_1) / sin(theta_2) == ior via glam::Vec3::refract
    let incident = vec3(0.0, 0.0, -1.0);
    let transmitted = incident.refract(normal, 1.0 / ior);
    let cos_theta1 = (-incident.dot(normal)).clamp(-1.0, 1.0);
    let cos_theta2 = (-transmitted.dot(normal)).clamp(-1.0, 1.0);
    let sin_theta1 = (1.0 - cos_theta1 * cos_theta1).sqrt();
    let sin_theta2 = (1.0 - cos_theta2 * cos_theta2).sqrt();
    assert!(
        ((sin_theta1 / sin_theta2) - ior).abs() < 1e-4,
        "Exact Snell's law sin(theta1)/sin(theta2) = {ior} violated!"
    );

    // Chromatic dispersion: Blue (1.488) must refract more strongly than Red (1.474)
    let [p_r, p_g, p_b] = refract_chromatic_rgb(pt, normal, 10.0, [1.474, 1.480, 1.488]);
    let shift_r = (p_r - pt).length();
    let shift_g = (p_g - pt).length();
    let shift_b = (p_b - pt).length();
    assert!(
        shift_b > shift_g && shift_g > shift_r && shift_r > 1.0,
        "Chromatic dispersion must obey shift_B > shift_G > shift_R (got R={shift_r:.3}, G={shift_g:.3}, B={shift_b:.3})"
    );
}

#[test]
fn tc_vitrea_03_lyon_meniscus_bridge_tessellation_and_schlick_fresnel() {
    let center = vec2(150.0, 150.0);
    let mesh = tessellate_meniscus_bridge(
        center,
        (30.0, 78.0, 6.0, 8.0),
        (-90.0, 22.0, 1.0),
        (-45.0, 17.0, 0.8),
    );
    assert!(
        mesh.positions.len() >= 12 && mesh.indices.len() >= 30 && mesh.indices.len().is_multiple_of(3),
        "Lyon meniscus tessellation must produce a true multi-triangle concave bridge mesh (>= 12 vertices, >= 10 triangles), got {} verts, {} indices",
        mesh.positions.len(),
        mesh.indices.len()
    );

    // Schlick-Fresnel: grazing rim normal (nz = 0.1) must produce much stronger reflectance than flat normal (nz = 1.0)
    let f_flat = evaluate_schlick_fresnel_and_blinn_phong(
        vec2(100.0, 100.0),
        vec3(0.0, 0.0, 1.0),
        Some(vec2(110.0, 100.0)),
        72.0,
        1.48,
    );
    let f_rim = evaluate_schlick_fresnel_and_blinn_phong(
        vec2(100.0, 100.0),
        vec3(0.995, 0.0, 0.1),
        Some(vec2(110.0, 100.0)),
        72.0,
        1.48,
    );
    assert!(f_rim > f_flat + 0.15, "Grazing Schlick-Fresnel rim must exceed flat center reflectance (flat={f_flat}, rim={f_rim})");

    let sec_s = sdf_annular_rounded_sector_sample(
        vec2(150.0, 95.0),
        center,
        (30.0, 78.0),
        (-90.0, 22.0),
        6.0,
    );
    let arc_s =
        sdf_curved_stadium_arc_sample(vec2(150.0, 52.0), center, (88.0, 108.0), (-118.0, -62.0));
    assert!(sec_s.distance < 0.0 && arc_s.distance < 0.0);
}

#[test]
fn tc_vitrea_04_crates_io_metadata_readme_licenses_and_doctest_readiness() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cargo_toml = include_str!("../Cargo.toml");
    for required_key in [
        "readme = \"README.md\"",
        "repository =",
        "documentation =",
        "keywords =",
        "categories =",
        "rust-version =",
        "exclude = [\"tests/**\"",
        "[package.metadata.docs.rs]",
        "broken_intra_doc_links = \"deny\"",
    ] {
        assert!(
            cargo_toml.contains(required_key),
            "REQ-016-00.3 violation: Cargo.toml missing required crates.io key `{required_key}`"
        );
    }
    for required_file in ["README.md", "LICENSE-MIT", "LICENSE-APACHE"] {
        let p = manifest_dir.join(required_file);
        assert!(
            p.is_file(),
            "REQ-016-00.3 violation: missing `{required_file}` in vitrea crate root"
        );
        let len = std::fs::metadata(&p).map_or(0, |m| m.len());
        assert!(len > 200, "REQ-016-00.3 violation: `{required_file}` must be non-trivial (> 200 bytes), got {len}");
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
        assert!(
            src.contains("//! ```") || src.contains("/// ```"),
            "REQ-016-00.3 violation: `{name}` must include at least one executable rustdoc example (`/// ``` ` or `//! ``` `)"
        );
        let has_raw_latex = src
            .lines()
            .filter(|l| l.trim_start().starts_with("///") || l.trim_start().starts_with("//!"))
            .any(|l| l.contains('$'));
        assert!(
            !has_raw_latex,
            "REQ-016-00.3 violation: `{name}` doc comments contain raw `$` LaTeX delimiters that render poorly on docs.rs"
        );
    }
}

#[test]
fn tc_vitrea_05_evaluate_glass_surface_sample_all_4_sdf_families_and_mc_purity() {
    let optics_src = include_str!("../src/optics.rs");
    let lib_src = include_str!("../src/lib.rs");
    for forbidden in [
        "RosetteOpticalScene",
        "RosetteCushionSpec",
        "render_rosette_liquid_glass_rgba",
        "is_light_mode",
        "0.895",
        "0.215",
        "0.955",
    ] {
        assert!(
            !optics_src.contains(forbidden) && !lib_src.contains(forbidden),
            "MC Purity violation: `vitrea` must not contain widget/UI token `{forbidden}`"
        );
    }

    let params = LiquidGlassOpticalParams::default();
    let cursor = Some(vec2(140.0, 90.0));

    // Verify coverage boundary semantics at d = -1.0, 0.0, +1.0
    let cov_in = evaluate_glass_surface_sample(
        vec2(0.0, 0.0),
        SdfSample2d {
            distance: -1.0,
            gradient: vec2(1.0, 0.0),
        },
        &params,
        cursor,
        72.0,
    );
    let cov_edge = evaluate_glass_surface_sample(
        vec2(0.0, 0.0),
        SdfSample2d {
            distance: 0.0,
            gradient: vec2(1.0, 0.0),
        },
        &params,
        cursor,
        72.0,
    );
    let cov_out = evaluate_glass_surface_sample(
        vec2(0.0, 0.0),
        SdfSample2d {
            distance: 1.0,
            gradient: vec2(1.0, 0.0),
        },
        &params,
        cursor,
        72.0,
    );
    assert!((cov_in.coverage - 1.0).abs() < 1e-5);
    assert!((cov_edge.coverage - 0.5).abs() < 1e-5 && cov_edge.dome_elevation.abs() < 1e-5);
    assert!(cov_out.coverage.abs() < 1e-5 && cov_out.dome_elevation.abs() < 1e-5);

    // Closed letter/oval polyline contour for Family 4
    let contour: Vec<Vec2> = (0..32)
        .map(|i| {
            let a = (i as f32 / 32.0) * std::f32::consts::TAU;
            vec2(100.0 + 40.0 * a.cos(), 100.0 + 40.0 * a.sin())
        })
        .collect();

    // For all 4 SDF primitive families, evaluate:
    // (a) a point on the curved inner bevel (-bevel_width < d < -0.5)
    // (b) a point deep on the flat interior plateau (d <= -bevel_width)
    let families: [(&str, Vec2, SdfSample2d, Vec2, SdfSample2d); 4] = [
        (
            "capsule",
            vec2(137.0, 100.0),
            sdf_rounded_capsule_sample(
                vec2(137.0, 100.0),
                vec2(100.0, 100.0),
                vec2(40.0, 20.0),
                12.0,
            ),
            vec2(100.0, 100.0),
            sdf_rounded_capsule_sample(
                vec2(100.0, 100.0),
                vec2(100.0, 100.0),
                vec2(40.0, 20.0),
                12.0,
            ),
        ),
        (
            "annular_sector",
            vec2(100.0, 25.0),
            sdf_annular_rounded_sector_sample(
                vec2(100.0, 25.0),
                vec2(100.0, 100.0),
                (30.0, 78.0),
                (-90.0, 25.0),
                6.0,
            ),
            vec2(100.0, 46.0),
            sdf_annular_rounded_sector_sample(
                vec2(100.0, 46.0),
                vec2(100.0, 100.0),
                (30.0, 78.0),
                (-90.0, 25.0),
                6.0,
            ),
        ),
        (
            "curved_stadium_arc",
            vec2(100.0, 18.0),
            sdf_curved_stadium_arc_sample(
                vec2(100.0, 18.0),
                vec2(100.0, 100.0),
                (64.0, 84.0),
                (-125.0, -55.0),
            ),
            vec2(100.0, 26.0),
            sdf_curved_stadium_arc_sample(
                vec2(100.0, 26.0),
                vec2(100.0, 100.0),
                (64.0, 84.0),
                (-125.0, -55.0),
            ),
        ),
        (
            "closed_polyline",
            vec2(137.0, 100.0),
            sdf_closed_polyline_sample(vec2(137.0, 100.0), &contour),
            vec2(100.0, 100.0),
            sdf_closed_polyline_sample(vec2(100.0, 100.0), &contour),
        ),
    ];

    for (name, pt_bevel, sdf_bevel, pt_plateau, sdf_plateau) in families {
        assert!(
            sdf_bevel.distance < -0.2 && sdf_bevel.distance > -params.bevel_width_pt,
            "{name}: bevel point must lie in (-bevel_width, -0.2), got {}",
            sdf_bevel.distance
        );
        assert!(
            sdf_plateau.distance <= -params.bevel_width_pt,
            "{name}: plateau point must lie at <= -bevel_width, got {}",
            sdf_plateau.distance
        );

        let gs_bevel: GlassSurfaceSample =
            evaluate_glass_surface_sample(pt_bevel, sdf_bevel, &params, cursor, 72.0);
        let gs_plateau: GlassSurfaceSample =
            evaluate_glass_surface_sample(pt_plateau, sdf_plateau, &params, cursor, 72.0);

        // 1. Unit normal invariant
        assert!(
            (gs_bevel.normal_3d.length() - 1.0).abs() < 1e-4,
            "{name}: bevel normal not unit"
        );
        assert!(
            (gs_plateau.normal_3d - vec3(0.0, 0.0, 1.0)).length() < 1e-4,
            "{name}: plateau normal must be +Z"
        );

        // 2. Monotone dome elevation invariant (0 < bevel < plateau == 1.0)
        assert!(
            gs_bevel.dome_elevation > 0.05 && gs_bevel.dome_elevation < 0.99,
            "{name}: bevel dome_elevation out of range: {}",
            gs_bevel.dome_elevation
        );
        assert!(
            (gs_plateau.dome_elevation - 1.0).abs() < 1e-5,
            "{name}: plateau dome_elevation must equal 1.0, got {}",
            gs_plateau.dome_elevation
        );

        // 3. Chromatic dispersion on bevel vs zero shift on plateau
        let [br, bg, bb] = gs_bevel.refracted_rgb_pts;
        let sr = (br - pt_bevel).length();
        let sg = (bg - pt_bevel).length();
        let sb = (bb - pt_bevel).length();
        assert!(
            sb > sg && sg > sr && sr > 0.05,
            "{name}: bevel chromatic dispersion must satisfy ||p_B - p|| > ||p_G - p|| > ||p_R - p|| > 0 (got R={sr}, G={sg}, B={sb})"
        );

        let [pr, pg, pb] = gs_plateau.refracted_rgb_pts;
        assert!(
            (pr - pt_plateau).length() < 1e-5
                && (pg - pt_plateau).length() < 1e-5
                && (pb - pt_plateau).length() < 1e-5,
            "{name}: flat interior plateau must produce zero refraction shift, got {:?}",
            gs_plateau.refracted_rgb_pts
        );

        // 4. Key illumination & fresnel specular bounds
        assert!((0.0..=1.0).contains(&gs_bevel.key_illumination));
        assert!((0.0..=1.0).contains(&gs_bevel.fresnel_specular));
        assert!(gs_bevel.fresnel_specular > gs_plateau.fresnel_specular);
    }
}

proptest! {
    #[test]
    fn prop_vitrea_unit_normal_and_jacobian_area_conservation(
        px in -80.0f32..80.0f32,
        py in -80.0f32..80.0f32,
        vx in -40.0f32..40.0f32,
        vy in -40.0f32..40.0f32,
    ) {
        let s_a = sdf_rounded_capsule_sample(vec2(px, py), vec2(-15.0, 0.0), vec2(25.0, 15.0), 8.0);
        let s_b = sdf_rounded_capsule_sample(vec2(px, py), vec2(15.0, 0.0), vec2(25.0, 15.0), 8.0);
        let s_u = sdf_smooth_union_with_grad(s_a, s_b, 8.0);
        let n = dome_normal_3d_from_sdf(s_u, 8.0);
        prop_assert!((n.length() - 1.0).abs() < 1e-3, "3D dome normal must always have unit length 1.0, got {}", n.length());

        // Verify area-preserving Jacobian det(J) == 1.0 for pure velocity stretch (press_amount == 0.0)
        let c = Vec2::ZERO;
        let vel = vec2(vx, vy);
        let p0 = deform_viscous_droplet_point(c, c, vel, 28.0, 0.0, (0.125, 0.0625));
        let px1 = deform_viscous_droplet_point(vec2(1.0, 0.0), c, vel, 28.0, 0.0, (0.125, 0.0625)) - p0;
        let py1 = deform_viscous_droplet_point(vec2(0.0, 1.0), c, vel, 28.0, 0.0, (0.125, 0.0625)) - p0;
        let det_j = px1.x * py1.y - px1.y * py1.x;
        prop_assert!((det_j - 1.0).abs() < 1e-4, "Area-preserving Jacobian det(J) must equal 1.0, got {det_j}");

        let params = LiquidGlassOpticalParams::default();
        let gs = evaluate_glass_surface_sample(vec2(px, py), s_u, &params, Some(vec2(20.0, -20.0)), 64.0);
        prop_assert!((0.0..=1.0).contains(&gs.coverage));
        prop_assert!((0.0..=1.0).contains(&gs.dome_elevation));
        prop_assert!((0.0..=1.0).contains(&gs.key_illumination));
        prop_assert!((0.0..=1.0).contains(&gs.fresnel_specular));
        prop_assert!((gs.normal_3d.length() - 1.0).abs() < 1e-3);
        if s_u.distance <= -params.bevel_width_pt {
            prop_assert!((gs.dome_elevation - 1.0).abs() < 1e-4);
            for refr_pt in gs.refracted_rgb_pts {
                prop_assert!((refr_pt - vec2(px, py)).length() < 1e-4);
            }
        }
    }
}
