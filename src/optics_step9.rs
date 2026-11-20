//! Parameterized Non-Linear Bevel Refraction, Bipolar Anisotropic Rim Glare,
//! Exponential SDF Attenuation, and CIE D65 LCH Colorimetry (`REQ-VITREA-06` & `REQ-VITREA-07`).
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
//! let sample = SdfSample2d { distance: -1.0, gradient: vec2(1.0, 0.0) };
//! let ([p_0, p_1, p_2], _, h_blur) = refract_bevel_chromatic_rgb(vec2(100.0, 50.0), sample, &params);
//! assert!((p_0 - vec2(100.0, 50.0)).length() > (p_1 - vec2(100.0, 50.0)).length());
//! assert!((p_1 - vec2(100.0, 50.0)).length() > (p_2 - vec2(100.0, 50.0)).length() && h_blur > 0.0);
//! let rgb = [0.25f32, 0.55, 0.85];
//! assert!((rgb[0] - cie_lch_to_srgb(srgb_to_cie_lch(rgb))[0]).abs() < 1e-3);
//! ```

use crate::optics::{GlassSurfaceSample, LiquidGlassOpticalParams};
use crate::sdf::SdfSample2d;
use glam::Vec2;

const EPSILON_MIN: f32 = 1e-4;
const LCH_MAX_L: f32 = 100.0;
const D65_WHITE: [f32; 3] = [0.950_47, 1.000_00, 1.088_83];
const LAB_EPS: f32 = 0.008_856;
const LAB_KAPPA: f32 = 903.3;

#[inline]
fn fast_pow_nonneg(base: f32, exp: f32) -> f32 {
    let b = base.max(0.0);
    if (exp - 2.0).abs() <= 1e-6 {
        b * b
    } else if (exp - 0.5).abs() <= 1e-6 {
        b.sqrt()
    } else if (exp - 5.0).abs() <= 1e-6 {
        b.powi(5)
    } else if (exp - 1.0).abs() <= 1e-6 {
        b
    } else {
        b.powf(exp.max(EPSILON_MIN))
    }
}

#[inline]
fn mix_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let w = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * w,
        a[1] + (b[1] - a[1]) * w,
        a[2] + (b[2] - a[2]) * w,
    ]
}

/// Evaluates the parameterized non-linear Snellius bevel edge factor `(f_edge, theta_i)`
/// across the inward bevel interval `0.0 <= -distance < params.bevel_width_pt` (`REQ-VITREA-06.2`).
#[inline]
pub fn snell_bevel_edge_factor(distance: f32, params: &LiquidGlassOpticalParams) -> (f32, f32) {
    let d_in = (-distance).max(0.0);
    let w_bevel = params.bevel_width_pt.max(EPSILON_MIN);
    if distance > 0.0 || d_in >= w_bevel {
        return (0.0, 0.0);
    }
    let eta = params.ior_glass.max(1.0);
    let x_r = (1.0 - d_in / w_bevel).clamp(0.0, 1.0);
    let sin_i = fast_pow_nonneg(x_r, params.bevel_angle_exponent).clamp(0.0, 1.0);
    let theta_i = sin_i.asin();
    let theta_t = (sin_i / eta).clamp(-1.0, 1.0).asin();
    let f_edge = (-(theta_t - theta_i).tan()).max(0.0);
    (f_edge, theta_i)
}

/// Evaluates parameterized wavelength-dispersed 2D background sample coordinates `([p_0, p_1, p_2], f_edge, h_blur)`
/// using `params.chromatic_channel_ratios`, `params.dispersion_gain`, and `params.blur_transition_exponent`.
#[inline]
pub fn refract_bevel_chromatic_rgb(
    pt: Vec2,
    sample: SdfSample2d,
    params: &LiquidGlassOpticalParams,
) -> ([Vec2; 3], f32, f32) {
    if sample.distance > 0.0 {
        return ([pt, pt, pt], 0.0, 0.0);
    }
    let w_bevel = params.bevel_width_pt.max(EPSILON_MIN);
    let d_in = -sample.distance;
    if d_in >= w_bevel {
        return ([pt, pt, pt], 0.0, 1.0);
    }
    let (f_edge, _theta_i) = snell_bevel_edge_factor(sample.distance, params);
    let h_blur = fast_pow_nonneg(
        (d_in / w_bevel).clamp(0.0, 1.0),
        params.blur_transition_exponent,
    );
    let n_inward = -sample.gradient.normalize_or_zero();
    let base_shift =
        n_inward * (f_edge * params.dome_thickness_pt * params.refraction_depth_factor);
    let [r0, r1, r2] = params.chromatic_channel_ratios;
    let gain = params.dispersion_gain;
    let pts = [
        pt + base_shift * (1.0 - (r0 - 1.0) * gain),
        pt + base_shift * (1.0 - (r1 - 1.0) * gain),
        pt + base_shift * (1.0 - (r2 - 1.0) * gain),
    ];
    (pts, f_edge, h_blur)
}

/// Evaluates parameterized power-law geometric Fresnel rim falloff and double-frequency bipolar
/// anisotropic glare `(f_fresnel, f_glare)` across primary and opposite caustic hemispheres.
#[inline]
pub fn anisotropic_bipolar_rim_glare(
    sample: SdfSample2d,
    params: &LiquidGlassOpticalParams,
    light_angle_override: Option<f32>,
) -> (f32, f32) {
    let r_f =
        (params.fresnel_range_ratio * params.bevel_width_pt.max(EPSILON_MIN)).max(EPSILON_MIN);
    let base_geo = (1.0 + sample.distance / r_f + params.fresnel_hardness).clamp(0.0, 1.0);
    if base_geo <= 0.0 {
        return (0.0, 0.0);
    }
    let f_geo = fast_pow_nonneg(base_geo, params.fresnel_exponent).clamp(0.0, 1.0);
    if sample.gradient.length_squared() <= EPSILON_MIN * EPSILON_MIN {
        return (f_geo, 0.0);
    }
    let phi = sample.gradient.y.atan2(sample.gradient.x);
    let theta_light = light_angle_override.unwrap_or(params.glare_angle_rad);
    let psi = (phi - std::f32::consts::FRAC_PI_4 + theta_light + std::f32::consts::PI)
        .rem_euclid(std::f32::consts::TAU)
        - std::f32::consts::PI;
    let is_opposite =
        (psi > -std::f32::consts::PI && psi < 0.0) || psi >= std::f32::consts::FRAC_PI_2;
    let w_side = if is_opposite {
        params.glare_lobe_gain * params.glare_opposite_lobe_ratio.max(0.0)
    } else {
        params.glare_lobe_gain
    };
    let u_angle = (0.5 + 0.5 * (psi + psi).sin()) * w_side;
    let exp_p = 0.1 + 2.0 * params.glare_convergence.clamp(0.0, 1.0);
    let f_angle = fast_pow_nonneg(u_angle, exp_p).clamp(0.0, 1.0);
    (f_geo, (f_geo * f_angle).clamp(0.0, 1.0))
}

/// Evaluates parameterized exponential SDF attenuation `exp(-|shifted_distance| / shadow_decay_length_pt) * shadow_max_opacity * intensity_scale`.
#[inline]
pub fn exponential_sdf_attenuation(
    shifted_distance: f32,
    params: &LiquidGlassOpticalParams,
    intensity_scale: f32,
) -> f32 {
    (-shifted_distance.abs() / params.shadow_decay_length_pt.max(EPSILON_MIN)).exp()
        * params.shadow_max_opacity.clamp(0.0, 1.0)
        * intensity_scale.clamp(0.0, 1.0)
}

/// Converts gamma-encoded sRGB `[r, g, b]` in `0.0..=1.0` to CIE D65 LCH `[L, C, H_deg]`.
pub fn srgb_to_cie_lch(rgb: [f32; 3]) -> [f32; 3] {
    let lin = rgb.map(|c| {
        let v = c.clamp(0.0, 1.0);
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    let x = (0.412_456_4 * lin[0] + 0.357_576_1 * lin[1] + 0.180_437_5 * lin[2]) / D65_WHITE[0];
    let y = (0.212_672_9 * lin[0] + 0.715_152_2 * lin[1] + 0.072_175 * lin[2]) / D65_WHITE[1];
    let z = (0.019_333_9 * lin[0] + 0.119_192 * lin[1] + 0.950_304_1 * lin[2]) / D65_WHITE[2];
    let lab_f = |t: f32| {
        if t > LAB_EPS {
            t.cbrt()
        } else {
            (LAB_KAPPA * t + 16.0) / 116.0
        }
    };
    let (fx, fy, fz) = (lab_f(x), lab_f(y), lab_f(z));
    let l = (116.0 * fy - 16.0).clamp(0.0, LCH_MAX_L);
    let (a, b) = (500.0 * (fx - fy), 200.0 * (fy - fz));
    let c = a.hypot(b);
    let h_deg = if c <= EPSILON_MIN {
        0.0
    } else {
        b.atan2(a).to_degrees().rem_euclid(360.0)
    };
    [l, c, h_deg]
}

/// Converts CIE D65 LCH `[L, C, H_deg]` back to gamma-encoded sRGB `[r, g, b]` clamped to `0.0..=1.0`.
pub fn cie_lch_to_srgb(lch: [f32; 3]) -> [f32; 3] {
    let l = lch[0].clamp(0.0, LCH_MAX_L);
    let c = lch[1].max(0.0);
    let (sin_h, cos_h) = lch[2].to_radians().sin_cos();
    let fy = (l + 16.0) / 116.0;
    let (fx, fz) = ((c * cos_h) / 500.0 + fy, fy - (c * sin_h) / 200.0);
    let finv = |u: f32| {
        let u3 = u * u * u;
        if u3 > LAB_EPS {
            u3
        } else {
            ((116.0 * u - 16.0) / LAB_KAPPA).max(0.0)
        }
    };
    let (x, y, z) = (
        D65_WHITE[0] * finv(fx),
        D65_WHITE[1] * finv(fy),
        D65_WHITE[2] * finv(fz),
    );
    let lin_rgb = [
        3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z,
        -0.969_266 * x + 1.876_010_8 * y + 0.041_556 * z,
        0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z,
    ];
    lin_rgb.map(|v_lin| {
        let v = v_lin.max(0.0);
        let s = if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        s.clamp(0.0, 1.0)
    })
}

/// Composes a dielectric Liquid Glass pixel in CIE D65 LCH space using the parameterized
/// surface properties in [`GlassSurfaceSample`] and [`LiquidGlassOpticalParams`],
/// bypassing LCH transforms when both Fresnel and glare weights vanish.
pub fn compose_dielectric_lch_pixel(
    sharp_rgb: [f32; 3],
    blur_rgb: [f32; 3],
    tint_rgba: [f32; 4],
    sample: &GlassSurfaceSample,
    params: &LiquidGlassOpticalParams,
    fresnel_gain: f32,
    glare_gain: f32,
) -> [f32; 4] {
    let refr = mix_rgb(sharp_rgb, blur_rgb, sample.blur_mix_weight);
    let tint_w = (tint_rgba[3] * params.base_tint_mix_scale).clamp(0.0, 1.0);
    let base_rgb = mix_rgb(refr, [tint_rgba[0], tint_rgba[1], tint_rgba[2]], tint_w);
    let fresnel_mix =
        (sample.fresnel_rim_factor * fresnel_gain * params.fresnel_mix_gain).clamp(0.0, 1.0);
    let f_g = (sample.bipolar_glare_factor * glare_gain).clamp(0.0, 1.0);
    let cov = sample.coverage.clamp(0.0, 1.0);
    if fresnel_mix <= 1e-6 && f_g <= 1e-6 {
        return [base_rgb[0], base_rgb[1], base_rgb[2], cov];
    }

    let [l, c, h] = srgb_to_cie_lch(base_rgb);
    let after_fresnel = if fresnel_mix > 1e-6 {
        let l_f =
            (l + params.fresnel_lch_lightness_boost * sample.fresnel_rim_factor * fresnel_gain)
                .clamp(0.0, LCH_MAX_L);
        mix_rgb(base_rgb, cie_lch_to_srgb([l_f, c, h]), fresnel_mix)
    } else {
        base_rgb
    };
    let final_rgb = if f_g > 1e-6 {
        let l_c = (l + params.glare_lch_lightness_boost * f_g).clamp(0.0, LCH_MAX_L);
        let c_c = (c + params.glare_lch_chroma_boost * f_g).max(0.0);
        mix_rgb(after_fresnel, cie_lch_to_srgb([l_c, c_c, h]), f_g)
    } else {
        after_fresnel
    };
    [
        final_rgb[0].clamp(0.0, 1.0),
        final_rgb[1].clamp(0.0, 1.0),
        final_rgb[2].clamp(0.0, 1.0),
        cov,
    ]
}
