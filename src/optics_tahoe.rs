//! Tahoe `QuartzCore` (`default.metallib` / `CA::ColorMatrix`) 5-Sublayer Optics & Colorimetry
//! (`REQ-VITREA-08` / `REQ-VITREA-09`).

use glam::{vec2, Vec2};

const EPS_MIN: f32 = 1e-4;

/// Evaluates Apple's exact quarter-circle meniscus lens displacement from `QuartzCore` `glass_background_base`
/// (`qc_mod_3.ll` lines 235–242): `t = clamp(d_in * inv_height, 0, 1)`, `disp = amount * (1 - sqrt((2 - t) * t))` (`REQ-VITREA-08.1`).
#[inline]
#[must_use]
pub fn quarter_circle_refraction_disp(d_in: f32, amount: f32, inv_height: f32) -> f32 {
    let t = (d_in * inv_height).clamp(0.0, 1.0);
    let circle = ((2.0 - t) * t).max(0.0).sqrt().clamp(0.0, 1.0);
    amount * (1.0 - circle)
}

/// Computes the exact `3×4` color matrix rows produced by `CA::ColorMatrix::set_ycc_composite` (`0x7ff8192168a2`)
/// for `(white, black, saturation, premul_fill_rgba)` (`REQ-VITREA-08.2`).
#[inline]
#[must_use]
pub fn ycc_composite_color_matrix(
    white: f32,
    black: f32,
    saturation: f32,
    premul_fill_rgba: [f32; 4],
) -> [[f32; 4]; 3] {
    const W: [f32; 3] = [0.212_59, 0.715_22, 0.072_19];
    let inv_a = 1.0 - premul_fill_rgba[3];
    let k_luma = inv_a * (white - black - saturation);
    let k_sat = inv_a * saturation;
    let base_bias = inv_a * black;
    [0, 1, 2].map(|i| {
        [
            k_luma * W[0] + if i == 0 { k_sat } else { 0.0 },
            k_luma * W[1] + if i == 1 { k_sat } else { 0.0 },
            k_luma * W[2] + if i == 2 { k_sat } else { 0.0 },
            base_bias + premul_fill_rgba[i],
        ]
    })
}

/// Multiplies an sRGB triple `rgb` by a `3×4` `CA::ColorMatrix` (`matrix_3x4`) and clamps to `0.0..=1.0` (`REQ-VITREA-08.2`).
#[inline]
#[must_use]
pub fn apply_ycc_color_matrix_3x4(rgb: [f32; 3], matrix_3x4: [[f32; 4]; 3]) -> [f32; 3] {
    matrix_3x4.map(|r| (r[0] * rgb[0] + r[1] * rgb[1] + r[2] * rgb[2] + r[3]).clamp(0.0, 1.0))
}

/// Evaluates Apple's luminance-damped edge-bleed blend weight `((darken^2 * w_dist)^2 * bleed_opacity)`
/// from `QuartzCore` `glass_background_base` (`qc_mod_3.ll` lines 509–536, `REQ-VITREA-08.3`).
#[inline]
#[must_use]
pub fn luminance_damped_edge_bleed_weight(
    face_rgb: [f32; 3],
    d_in: f32,
    bleed_dist_pt: f32,
    bleed_opacity: f32,
    darken_blend: bool,
) -> f32 {
    let luma = (0.2125 * face_rgb[0] + 0.7154 * face_rgb[1] + 0.0721 * face_rgb[2]).clamp(0.0, 1.0);
    let w_dist = (1.0 - d_in.max(0.0) / bleed_dist_pt.max(EPS_MIN)).clamp(0.0, 1.0);
    let darken = if darken_blend { 1.0 - luma } else { 1.0 };
    let term = darken * darken * w_dist;
    (term * term * bleed_opacity).clamp(0.0, 1.0)
}

/// Applies Sublayer 1's `CAPortalLayer` `4×5` `vibrantColorMatrix` (`REQ-VITREA-09.3`).
#[inline]
#[must_use]
pub fn apply_sublayer1_vibrant_color_matrix(rgb: [f32; 3]) -> [f32; 3] {
    const M: [[f32; 4]; 3] = [
        [0.808_66, -0.643_75, -0.064_91, 0.0],
        [-0.191_33, 0.356_32, -0.064_99, 0.0],
        [-0.191_39, -0.643_63, 0.935_02, 0.0],
    ];
    apply_ycc_color_matrix_3x4(rgb, M)
}

/// Evaluates Sublayer 2's 4-stop piecewise blur opacity ramp across `blur_distances` (`REQ-VITREA-09.4`).
#[inline]
#[must_use]
pub fn evaluate_piecewise_blur_opacity(
    d_eff: f32,
    blur_opacities: [f32; 4],
    blur_distances: [f32; 4],
) -> f32 {
    if d_eff <= blur_distances[0] {
        return blur_opacities[0].clamp(0.0, 1.0);
    }
    for i in 0..3 {
        if d_eff <= blur_distances[i + 1] {
            let span = (blur_distances[i + 1] - blur_distances[i]).max(EPS_MIN);
            let t = ((d_eff - blur_distances[i]) / span).clamp(0.0, 1.0);
            return (blur_opacities[i] + t * (blur_opacities[i + 1] - blur_opacities[i])).clamp(0.0, 1.0);
        }
    }
    blur_opacities[3].clamp(0.0, 1.0)
}

/// Applies Sublayer 3's `CASDFLayer` + `CASDFFillEffect` (`screenBlendMode`) composite (`REQ-VITREA-09.5`).
#[inline]
#[must_use]
pub fn apply_sublayer3_screen_fill(
    rgb: [f32; 3],
    fill_rgb: [f32; 3],
    fill_alpha: f32,
    opacity: f32,
) -> [f32; 3] {
    let a = (fill_alpha * opacity).clamp(0.0, 1.0);
    [0, 1, 2].map(|i| {
        let c = rgb[i].clamp(0.0, 1.0);
        let s = fill_rgb[i].clamp(0.0, 1.0) * a;
        (c + s - c * s).clamp(0.0, 1.0)
    })
}

/// Evaluates Sublayer 4 (`CASDFKeyFillHighlightEffect`) & Sublayer 5 (`CASDFGlassHighlightEffect`, `plusL`)
/// additive rim highlight contribution (`REQ-VITREA-09.6`).
#[inline]
#[must_use]
pub fn evaluate_sublayer4_5_rim_highlights(
    d_in: f32,
    normal: Vec2,
    key_fill_opacity: f32,
    glass_hl_opacity: f32,
    glass_hl_angle_rad: f32,
    glass_hl_height_pt: f32,
    blur_luma: f32,
) -> f32 {
    if d_in < 0.0 {
        return 0.0;
    }
    let h = glass_hl_height_pt.max(0.5);
    let rim_band = (1.0 - d_in / (h * 2.5)).clamp(0.0, 1.0).powi(2);
    if rim_band <= 1e-6 {
        return 0.0;
    }
    let n = normal.try_normalize().unwrap_or(Vec2::X);
    let (sin_a, cos_a) = glass_hl_angle_rad.sin_cos();
    let dir = vec2(-cos_a, -sin_a);
    let dot_hl = n.dot(dir);
    let bipolar = dot_hl.max(0.0).powi(2) + 0.55 * (-dot_hl).max(0.0).powi(2);
    let luma_damp = 1.0 - 0.65 * blur_luma.clamp(0.0, 1.0).powi(2);
    let sub4 = rim_band * key_fill_opacity.clamp(0.0, 1.0) * 0.35;
    let sub5 = rim_band * glass_hl_opacity.clamp(0.0, 1.0) * (0.20 + 0.80 * bipolar) * luma_damp;
    (sub4 + sub5).clamp(0.0, 1.0)
}
