//! Parameterized Non-Linear Bevel Refraction, Bipolar Anisotropic Rim Glare,
//! Exponential SDF Attenuation, and CIE D65 LCH Colorimetry (`REQ-VITREA-06`).
//!
//! ## Example
//!
//! ```
//! use glam::vec2;
//! use vitrea::optics::{
//!     cie_lch_to_srgb, refract_bevel_chromatic_rgb, snell_bevel_edge_factor, srgb_to_cie_lch,
//!     LiquidGlassOpticalParams,
//! };
//! use vitrea::SdfSample2d;
//!
//! let params = LiquidGlassOpticalParams::default();
//! let (f_edge, theta_i) = snell_bevel_edge_factor(-1.0, &params);
//! assert!(f_edge > 0.30 && theta_i > 0.80);
//!
//! let sample = SdfSample2d { distance: -1.0, gradient: vec2(1.0, 0.0) };
//! let ([p_0, p_1, p_2], _, h_blur) = refract_bevel_chromatic_rgb(vec2(100.0, 50.0), sample, &params);
//! assert!((p_0 - vec2(100.0, 50.0)).length() > (p_1 - vec2(100.0, 50.0)).length());
//! assert!((p_1 - vec2(100.0, 50.0)).length() > (p_2 - vec2(100.0, 50.0)).length());
//! assert!(h_blur > 0.0 && h_blur < 1.0);
//!
//! let rgb = [0.25f32, 0.55, 0.85];
//! let rt = cie_lch_to_srgb(srgb_to_cie_lch(rgb));
//! assert!((rgb[0] - rt[0]).abs() < 1e-3);
//! ```

use crate::optics::{GlassSurfaceSample, LiquidGlassOpticalParams};
use crate::sdf::SdfSample2d;
use glam::Vec2;

const EPSILON_MIN: f32 = 1e-4;
const FULL_TURN_DEG: f32 = 360.0;
const LCH_MAX_LIGHTNESS: f32 = 100.0;
const SRGB_LINEAR_CUTOFF: f32 = 0.04045;
const SRGB_GAMMA_CUTOFF: f32 = 0.003_130_8;
const SRGB_LOW_SLOPE: f32 = 12.92;
const SRGB_ALPHA_OFFSET: f32 = 0.055;
const SRGB_ALPHA_SCALE: f32 = 1.055;
const SRGB_GAMMA: f32 = 2.4;
const D65_WHITE_X: f32 = 0.950_47;
const D65_WHITE_Y: f32 = 1.000_00;
const D65_WHITE_Z: f32 = 1.088_83;
const CIE_LAB_EPSILON: f32 = 0.008_856;
const CIE_LAB_KAPPA: f32 = 903.3;
const CIE_LAB_L_SCALE: f32 = 116.0;
const CIE_LAB_L_OFFSET: f32 = 16.0;
const CIE_LAB_A_SCALE: f32 = 500.0;
const CIE_LAB_B_SCALE: f32 = 200.0;

/// Evaluates the parameterized non-linear Snellius bevel edge factor `(f_edge, theta_i)`
/// across the inward bevel interval `0.0 <= -distance < params.bevel_width_pt` (`REQ-VITREA-06.2`).
pub fn snell_bevel_edge_factor(distance: f32, params: &LiquidGlassOpticalParams) -> (f32, f32) {
    let d_in = (-distance).max(0.0);
    let w_bevel = params.bevel_width_pt.max(EPSILON_MIN);
    if distance > 0.0 || d_in >= w_bevel {
        return (0.0, 0.0);
    }
    let eta = params.ior_glass.max(1.0);
    let x_r = (1.0 - d_in / w_bevel).clamp(0.0, 1.0);
    let p_exp = params.bevel_angle_exponent.max(EPSILON_MIN);
    let theta_i = x_r.powf(p_exp).clamp(-1.0, 1.0).asin();
    let sin_t = (theta_i.sin() / eta).clamp(-1.0, 1.0);
    let theta_t = sin_t.asin();
    let f_edge = (-(theta_t - theta_i).tan()).max(0.0);
    (f_edge, theta_i)
}

/// Evaluates parameterized wavelength-dispersed 2D background sample coordinates `([p_0, p_1, p_2], f_edge, h_blur)`
/// using `params.chromatic_channel_ratios`, `params.dispersion_gain`, and `params.blur_transition_exponent`.
pub fn refract_bevel_chromatic_rgb(
    pt: Vec2,
    sample: SdfSample2d,
    params: &LiquidGlassOpticalParams,
) -> ([Vec2; 3], f32, f32) {
    let (f_edge, _theta_i) = snell_bevel_edge_factor(sample.distance, params);
    let d_in = (-sample.distance).max(0.0);
    let w_bevel = params.bevel_width_pt.max(EPSILON_MIN);
    let blur_exp = params.blur_transition_exponent.max(EPSILON_MIN);
    let h_blur = if sample.distance > 0.0 {
        0.0
    } else {
        (d_in / w_bevel).clamp(0.0, 1.0).powf(blur_exp)
    };
    let n_inward = -sample.gradient.normalize_or_zero();
    let d_ref = params.dome_thickness_pt * params.refraction_depth_factor;
    let base_shift = n_inward * (f_edge * d_ref);
    let ratios = params.chromatic_channel_ratios;
    let gain = params.dispersion_gain;
    let pts = [
        pt + base_shift * (1.0 - (ratios[0] - 1.0) * gain),
        pt + base_shift * (1.0 - (ratios[1] - 1.0) * gain),
        pt + base_shift * (1.0 - (ratios[2] - 1.0) * gain),
    ];
    (pts, f_edge, h_blur)
}

/// Evaluates parameterized power-law geometric Fresnel rim falloff and double-frequency bipolar
/// anisotropic glare `(f_fresnel, f_glare)` across primary and opposite caustic hemispheres.
pub fn anisotropic_bipolar_rim_glare(
    sample: SdfSample2d,
    params: &LiquidGlassOpticalParams,
    light_angle_override: Option<f32>,
) -> (f32, f32) {
    let w_bevel = params.bevel_width_pt.max(EPSILON_MIN);
    let r_f = (params.fresnel_range_ratio * w_bevel).max(EPSILON_MIN);
    let base_geo = (1.0 + sample.distance / r_f + params.fresnel_hardness).clamp(0.0, 1.0);
    let f_geo = base_geo
        .powf(params.fresnel_exponent.max(EPSILON_MIN))
        .clamp(0.0, 1.0);
    if sample.gradient.length_squared() <= EPSILON_MIN * EPSILON_MIN {
        return (f_geo, 0.0);
    }
    let phi = sample.gradient.y.atan2(sample.gradient.x);
    let theta_light = light_angle_override.unwrap_or(params.glare_angle_rad);
    let psi_raw = phi - std::f32::consts::FRAC_PI_4 + theta_light;
    let psi =
        (psi_raw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    let is_opposite_hemisphere =
        (psi > -std::f32::consts::PI && psi < 0.0) || psi >= std::f32::consts::FRAC_PI_2;
    let w_side = if is_opposite_hemisphere {
        params.glare_lobe_gain * params.glare_opposite_lobe_ratio.max(0.0)
    } else {
        params.glare_lobe_gain
    };
    let alpha_g = (psi + psi).sin();
    let u_angle = (0.5 + 0.5 * alpha_g) * w_side;
    let exp_p = 0.1 + 2.0 * params.glare_convergence.clamp(0.0, 1.0);
    let f_angle = u_angle.max(0.0).powf(exp_p).clamp(0.0, 1.0);
    (f_geo, (f_geo * f_angle).clamp(0.0, 1.0))
}

/// Evaluates parameterized exponential SDF attenuation `exp(-|shifted_distance| / shadow_decay_length_pt) * shadow_max_opacity * intensity_scale`.
pub fn exponential_sdf_attenuation(
    shifted_distance: f32,
    params: &LiquidGlassOpticalParams,
    intensity_scale: f32,
) -> f32 {
    let decay_len = params.shadow_decay_length_pt.max(EPSILON_MIN);
    (-shifted_distance.abs() / decay_len).exp()
        * params.shadow_max_opacity.clamp(0.0, 1.0)
        * intensity_scale.clamp(0.0, 1.0)
}

/// Converts gamma-encoded sRGB `[r, g, b]` in `0.0..=1.0` to CIE D65 LCH `[L, C, H_deg]`
/// (`L in 0.0..=100.0`, `C >= 0.0`, `H_deg in 0.0..360.0`).
pub fn srgb_to_cie_lch(rgb: [f32; 3]) -> [f32; 3] {
    let lin = rgb.map(|c| {
        let v = c.clamp(0.0, 1.0);
        if v <= SRGB_LINEAR_CUTOFF {
            v / SRGB_LOW_SLOPE
        } else {
            ((v + SRGB_ALPHA_OFFSET) / SRGB_ALPHA_SCALE).powf(SRGB_GAMMA)
        }
    });
    let x = (0.412_456_4 * lin[0] + 0.357_576_1 * lin[1] + 0.180_437_5 * lin[2]) / D65_WHITE_X;
    let y = (0.212_672_9 * lin[0] + 0.715_152_2 * lin[1] + 0.072_175 * lin[2]) / D65_WHITE_Y;
    let z = (0.019_333_9 * lin[0] + 0.119_192 * lin[1] + 0.950_304_1 * lin[2]) / D65_WHITE_Z;

    let lab_f = |t: f32| -> f32 {
        if t > CIE_LAB_EPSILON {
            t.cbrt()
        } else {
            (CIE_LAB_KAPPA * t + CIE_LAB_L_OFFSET) / CIE_LAB_L_SCALE
        }
    };
    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    let l = (CIE_LAB_L_SCALE * fy - CIE_LAB_L_OFFSET).clamp(0.0, LCH_MAX_LIGHTNESS);
    let a = CIE_LAB_A_SCALE * (fx - fy);
    let b = CIE_LAB_B_SCALE * (fy - fz);
    let c = (a * a + b * b).sqrt();
    let h_deg = if c <= EPSILON_MIN {
        0.0
    } else {
        b.atan2(a).to_degrees().rem_euclid(FULL_TURN_DEG)
    };
    [l, c, h_deg]
}

/// Converts CIE D65 LCH `[L, C, H_deg]` back to gamma-encoded sRGB `[r, g, b]` clamped to `0.0..=1.0`.
pub fn cie_lch_to_srgb(lch: [f32; 3]) -> [f32; 3] {
    let l = lch[0].clamp(0.0, LCH_MAX_LIGHTNESS);
    let c = lch[1].max(0.0);
    let h_rad = lch[2].to_radians();
    let a = c * h_rad.cos();
    let b = c * h_rad.sin();

    let fy = (l + CIE_LAB_L_OFFSET) / CIE_LAB_L_SCALE;
    let fx = a / CIE_LAB_A_SCALE + fy;
    let fz = fy - b / CIE_LAB_B_SCALE;
    let lab_finv = |u: f32| -> f32 {
        let u3 = u * u * u;
        if u3 > CIE_LAB_EPSILON {
            u3
        } else {
            ((CIE_LAB_L_SCALE * u - CIE_LAB_L_OFFSET) / CIE_LAB_KAPPA).max(0.0)
        }
    };
    let x = D65_WHITE_X * lab_finv(fx);
    let y = D65_WHITE_Y * lab_finv(fy);
    let z = D65_WHITE_Z * lab_finv(fz);

    let r_lin = 3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z;
    let g_lin = -0.969_266 * x + 1.876_010_8 * y + 0.041_556 * z;
    let b_lin = 0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z;

    [r_lin, g_lin, b_lin].map(|v_lin| {
        let v = v_lin.max(0.0);
        let s = if v <= SRGB_GAMMA_CUTOFF {
            SRGB_LOW_SLOPE * v
        } else {
            SRGB_ALPHA_SCALE * v.powf(1.0 / SRGB_GAMMA) - SRGB_ALPHA_OFFSET
        };
        s.clamp(0.0, 1.0)
    })
}

/// Composes a dielectric Liquid Glass pixel in CIE D65 LCH space using the parameterized
/// surface properties in [`GlassSurfaceSample`] and [`LiquidGlassOpticalParams`].
pub fn compose_dielectric_lch_pixel(
    sharp_rgb: [f32; 3],
    blur_rgb: [f32; 3],
    tint_rgba: [f32; 4],
    sample: &GlassSurfaceSample,
    params: &LiquidGlassOpticalParams,
    fresnel_gain: f32,
    glare_gain: f32,
) -> [f32; 4] {
    let mix3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        let w = t.clamp(0.0, 1.0);
        [
            a[0] + (b[0] - a[0]) * w,
            a[1] + (b[1] - a[1]) * w,
            a[2] + (b[2] - a[2]) * w,
        ]
    };
    let refr = mix3(sharp_rgb, blur_rgb, sample.blur_mix_weight);
    let tint_w = (tint_rgba[3] * params.base_tint_mix_scale).clamp(0.0, 1.0);
    let base_rgb = mix3(refr, [tint_rgba[0], tint_rgba[1], tint_rgba[2]], tint_w);

    let [l, c, h] = srgb_to_cie_lch(base_rgb);
    let l_fresnel =
        (l + params.fresnel_lch_lightness_boost * sample.fresnel_rim_factor * fresnel_gain)
            .clamp(0.0, LCH_MAX_LIGHTNESS);
    let fresnel_rgb = cie_lch_to_srgb([l_fresnel, c, h]);
    let fresnel_mix =
        (sample.fresnel_rim_factor * fresnel_gain * params.fresnel_mix_gain).clamp(0.0, 1.0);
    let after_fresnel = mix3(base_rgb, fresnel_rgb, fresnel_mix);

    let f_g = (sample.bipolar_glare_factor * glare_gain).clamp(0.0, 1.0);
    let l_caustic = (l + params.glare_lch_lightness_boost * f_g).clamp(0.0, LCH_MAX_LIGHTNESS);
    let c_caustic = (c + params.glare_lch_chroma_boost * f_g).max(0.0);
    let caustic_rgb = cie_lch_to_srgb([l_caustic, c_caustic, h]);
    let final_rgb = mix3(after_fresnel, caustic_rgb, f_g);

    [
        final_rgb[0].clamp(0.0, 1.0),
        final_rgb[1].clamp(0.0, 1.0),
        final_rgb[2].clamp(0.0, 1.0),
        sample.coverage.clamp(0.0, 1.0),
    ]
}
