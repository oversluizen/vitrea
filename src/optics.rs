//! 3D Dome Normal, Exact 3D Vector Snellius Refraction (`glam::Vec3::refract`),
//! Parameterized Non-Linear Bevel Refraction, Bipolar Anisotropic Rim Glare,
//! CIE D65 LCH SIMD Colorimetry, and Physical Schlick-Fresnel Optics (`vitrea::optics`).
//!
//! ## Example
//!
//! ```
//! use glam::{vec2, vec3};
//! use vitrea::optics::{
//!     cie_lch_to_srgb, refract_chromatic_rgb, refract_ray_snell_3d, snell_bevel_edge_factor,
//!     srgb_to_cie_lch, LiquidGlassOpticalParams,
//! };
//!
//! let params = LiquidGlassOpticalParams::default();
//! let pt = vec2(100.0, 100.0);
//! let tilted_normal = vec3(0.70710677, 0.0, 0.70710677);
//! let refracted = refract_ray_snell_3d(pt, tilted_normal, params.dome_thickness_pt, params.ior_glass);
//! assert!(refracted.x < pt.x);
//! let [r, g, b] = refract_chromatic_rgb(pt, tilted_normal, params.dome_thickness_pt, params.ior_dispersion_rgb);
//! assert!((b - pt).length() > (g - pt).length() && (g - pt).length() > (r - pt).length());
//! let (f_edge, theta_i) = snell_bevel_edge_factor(-1.0, &params);
//! assert!(f_edge > 0.30 && theta_i > 0.80);
//! let rgb = [0.25f32, 0.55, 0.85];
//! assert!((rgb[0] - cie_lch_to_srgb(srgb_to_cie_lch(rgb))[0]).abs() < 1e-3);
//! ```

use crate::sdf::SdfSample2d;
use glam::{vec2, vec3, Mat3, Vec2, Vec3};
use serde::{Deserialize, Serialize};

const EPS_MIN: f32 = 1e-4;
const LCH_MAX_L: f32 = 100.0;
const D65_WHITE: Vec3 = Vec3::new(0.950_47, 1.000_00, 1.088_83);
const SRGB_TO_XYZ_D65: Mat3 = Mat3::from_cols(
    Vec3::new(0.412_456_4, 0.212_672_9, 0.019_333_9),
    Vec3::new(0.357_576_1, 0.715_152_2, 0.119_192),
    Vec3::new(0.180_437_5, 0.072_175, 0.950_304_1),
);
const XYZ_D65_TO_SRGB: Mat3 = Mat3::from_cols(
    Vec3::new(3.240_454_2, -0.969_266, 0.055_643_4),
    Vec3::new(-1.537_138_5, 1.876_010_8, -0.204_025_9),
    Vec3::new(-0.498_531_4, 0.041_556, 1.057_225_2),
);

/// Normative optical and colorimetric parameters for a 2.5D/3D Liquid Glass dielectric lens (`ior_glass = 1.48`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LiquidGlassOpticalParams {
    /// Refractive index of glass (`eta_glass = 1.48`).
    pub ior_glass: f32,
    /// Chromatic RGB refractive indices (`[eta_R, eta_G, eta_B] = [1.474, 1.480, 1.488]`).
    pub ior_dispersion_rgb: [f32; 3],
    /// Dielectric normal-incidence reflectance (`F0 = ((eta - 1) / (eta + 1))^2 ≈ 0.0375`).
    pub fresnel_f0: f32,
    /// Bevel curvature width in points (`8.0pt`).
    pub bevel_width_pt: f32,
    /// Optical dome thickness in points (`6.0pt`).
    pub dome_thickness_pt: f32,
    /// Dual-Kawase backdrop vibrancy saturation multiplier (`1.50`).
    pub vibrancy_chroma_boost: f32,
    /// Smooth-minimum meniscus merge radius in points (`6.0pt`).
    pub meniscus_merge_k_pt: f32,
    /// Exponent `p` in the non-linear bevel incident angle profile `theta_I = asin(x_R^p)` (`2.0`).
    pub bevel_angle_exponent: f32,
    /// Multiplier on `dome_thickness_pt` for lateral bevel ray displacement (`1.4`).
    pub refraction_depth_factor: f32,
    /// Relative per-channel wavelength ratios `[N_R, N_G, N_B]` (`[0.98, 1.00, 1.02]`).
    pub chromatic_channel_ratios: [f32; 3],
    /// Chromatic dispersion amplification factor (`7.0`).
    pub dispersion_gain: f32,
    /// Exponent mapping normalized inward bevel depth to sharp-vs-blurred backdrop interpolation weight (`0.5`).
    pub blur_transition_exponent: f32,
    /// Fresnel geometric decay range relative to `bevel_width_pt` (`1.5`).
    pub fresnel_range_ratio: f32,
    /// Baseline rim offset inside the geometric Fresnel power curve (`0.20`).
    pub fresnel_hardness: f32,
    /// Dielectric geometric power-law falloff exponent (`5.0`).
    pub fresnel_exponent: f32,
    /// CIE `L*` lightness delta at full Fresnel rim reflectance (`20.0`).
    pub fresnel_lch_lightness_boost: f32,
    /// Blend weight for the CIE LCH Fresnel rim highlight (`0.70`).
    pub fresnel_mix_gain: f32,
    /// Primary directional light azimuth angle in radians (`-FRAC_PI_4`).
    pub glare_angle_rad: f32,
    /// Primary angular glare lobe amplitude (`1.2`).
    pub glare_lobe_gain: f32,
    /// Opposite farside caustic crescent amplitude ratio relative to the primary lobe (`0.80`).
    pub glare_opposite_lobe_ratio: f32,
    /// Angular concentration parameter controlling bipolar glare lobe sharpness (`0.50`).
    pub glare_convergence: f32,
    /// CIE `L*` lightness delta for anisotropic glare and opposite caustic crescent (`150.0`).
    pub glare_lch_lightness_boost: f32,
    /// CIE `C*` chroma delta for saturated caustic rim glow (`30.0`).
    pub glare_lch_chroma_boost: f32,
    /// Scaling factor applied to `tint_rgba[3]` when mixing material tint over the refracted backdrop (`0.80`).
    pub base_tint_mix_scale: f32,
    /// Exponential SDF shadow attenuation decay length in points (`12.5`).
    pub shadow_decay_length_pt: f32,
    /// Peak exponential SDF shadow attenuation opacity (`0.60`).
    pub shadow_max_opacity: f32,
}

impl Default for LiquidGlassOpticalParams {
    fn default() -> Self {
        Self {
            ior_glass: 1.48,
            ior_dispersion_rgb: [1.474, 1.480, 1.488],
            fresnel_f0: 0.0375,
            bevel_width_pt: 8.0,
            dome_thickness_pt: 6.0,
            vibrancy_chroma_boost: 1.50,
            meniscus_merge_k_pt: 6.0,
            bevel_angle_exponent: 2.0,
            refraction_depth_factor: 1.4,
            chromatic_channel_ratios: [0.98, 1.00, 1.02],
            dispersion_gain: 7.0,
            blur_transition_exponent: 0.5,
            fresnel_range_ratio: 1.5,
            fresnel_hardness: 0.20,
            fresnel_exponent: 5.0,
            fresnel_lch_lightness_boost: 20.0,
            fresnel_mix_gain: 0.70,
            glare_angle_rad: -std::f32::consts::FRAC_PI_4,
            glare_lobe_gain: 1.2,
            glare_opposite_lobe_ratio: 0.80,
            glare_convergence: 0.50,
            glare_lch_lightness_boost: 150.0,
            glare_lch_chroma_boost: 30.0,
            base_tint_mix_scale: 0.80,
            shadow_decay_length_pt: 12.5,
            shadow_max_opacity: 0.60,
        }
    }
}

/// Evaluates the universal 3D outward unit surface normal `N(p) = (nx, ny, nz)` from any 2D [`SdfSample2d`].
#[inline]
pub fn dome_normal_3d_from_sdf(sample: SdfSample2d, bevel_width: f32) -> Vec3 {
    let w = bevel_width.max(EPS_MIN);
    let g_len_sq = sample.gradient.length_squared();
    if sample.distance <= -w || g_len_sq <= 1e-12 {
        return Vec3::Z;
    }
    let s = ((-sample.distance) / w).clamp(0.0, 1.0);
    let (sin_t, cos_t) = (s * s * (3.0 - 2.0 * s) * std::f32::consts::FRAC_PI_2).sin_cos();
    let g = sample.gradient * g_len_sq.sqrt().recip();
    vec3(g.x * cos_t, g.y * cos_t, sin_t).normalize_or(Vec3::Z)
}

/// Refracts a 2D screen point `pt` through a curved glass dome with 3D surface normal `normal_3d`.
#[inline]
pub fn refract_ray_snell_3d(pt: Vec2, normal_3d: Vec3, thickness: f32, ior: f32) -> Vec2 {
    if normal_3d.x == 0.0 && normal_3d.y == 0.0 {
        return pt;
    }
    let n = normal_3d.normalize_or(Vec3::Z);
    let transmitted = Vec3::NEG_Z.refract(n, 1.0 / ior.max(1.0));
    if transmitted == Vec3::ZERO {
        let reflected = Vec3::NEG_Z.reflect(n);
        return pt + vec2(reflected.x, reflected.y) * thickness;
    }
    pt + vec2(transmitted.x, transmitted.y) * (thickness / (-transmitted.z).max(0.25))
}

/// Evaluates chromatic dispersion across Red, Green, and Blue wavelengths (`ior_rgb = [1.474, 1.480, 1.488]`).
#[inline]
pub fn refract_chromatic_rgb(
    pt: Vec2,
    normal_3d: Vec3,
    thickness: f32,
    ior_rgb: [f32; 3],
) -> [Vec2; 3] {
    if normal_3d.x == 0.0 && normal_3d.y == 0.0 {
        return [pt, pt, pt];
    }
    ior_rgb.map(|ior| refract_ray_snell_3d(pt, normal_3d, thickness, ior))
}

/// Evaluates the physical Schlick-Fresnel fifth-power reflectance combined with 3D Blinn-Phong proximity glint.
#[inline]
pub fn evaluate_schlick_fresnel_and_blinn_phong(
    vertex_pos: Vec2,
    normal_3d: Vec3,
    cursor_pos: Option<Vec2>,
    proximity_radius: f32,
    ior: f32,
) -> f32 {
    let n = normal_3d.normalize_or(Vec3::Z);
    let n_eff = ior.max(1.0);
    let f0 = ((n_eff - 1.0) / (n_eff + 1.0)).powi(2);
    let cos_theta = n.z.clamp(0.0, 1.0);
    let one_minus_cos = 1.0 - cos_theta;
    let schlick = f0 + (1.0 - f0) * one_minus_cos.powi(5);
    let Some(c_pos) = cursor_pos else {
        return schlick.clamp(0.0, 1.0);
    };
    let delta = c_pos - vertex_pos;
    let r_prox = proximity_radius.max(1.0);
    let atten = 1.0 / (1.0 + delta.length_squared() / (r_prox * r_prox));
    let light_dir = vec3(delta.x, delta.y, r_prox * 0.5).normalize_or(Vec3::Z);
    let half_vec = (light_dir + Vec3::Z).normalize_or(Vec3::Z);
    let n_dot_l = (n.x * light_dir.x + n.y * light_dir.y).clamp(0.0, 1.0);
    let spec_blinn = n.dot(half_vec).clamp(0.0, 1.0).powi(8) * one_minus_cos;
    (atten * (schlick * (0.5 + 0.5 * n_dot_l) + spec_blinn)).clamp(0.0, 1.0)
}

/// Evaluates the parameterized non-linear Snellius bevel edge factor `(f_edge, theta_i)` (`REQ-VITREA-06.2`).
#[inline]
pub fn snell_bevel_edge_factor(distance: f32, params: &LiquidGlassOpticalParams) -> (f32, f32) {
    let d_in = (-distance).max(0.0);
    let w_bevel = params.bevel_width_pt.max(EPS_MIN);
    if distance > 0.0 || d_in >= w_bevel {
        return (0.0, 0.0);
    }
    let x_r = (1.0 - d_in / w_bevel).clamp(0.0, 1.0);
    let sin_i = x_r
        .powf(params.bevel_angle_exponent.max(EPS_MIN))
        .clamp(0.0, 1.0);
    let theta_i = sin_i.asin();
    let theta_t = (sin_i / params.ior_glass.max(1.0)).clamp(-1.0, 1.0).asin();
    ((-(theta_t - theta_i).tan()).max(0.0), theta_i)
}

/// Evaluates parameterized wavelength-dispersed 2D background sample coordinates `([p_0, p_1, p_2], f_edge, h_blur)`.
#[inline]
pub fn refract_bevel_chromatic_rgb(
    pt: Vec2,
    sample: SdfSample2d,
    params: &LiquidGlassOpticalParams,
) -> ([Vec2; 3], f32, f32) {
    if sample.distance > 0.0 {
        return ([pt, pt, pt], 0.0, 0.0);
    }
    let w_bevel = params.bevel_width_pt.max(EPS_MIN);
    let d_in = -sample.distance;
    if d_in >= w_bevel {
        return ([pt, pt, pt], 0.0, 1.0);
    }
    let (f_edge, _) = snell_bevel_edge_factor(sample.distance, params);
    let h_blur = (d_in / w_bevel)
        .clamp(0.0, 1.0)
        .powf(params.blur_transition_exponent.max(EPS_MIN));
    let base_shift = -sample.gradient.normalize_or_zero()
        * (f_edge * params.dome_thickness_pt * params.refraction_depth_factor);
    let pts = params
        .chromatic_channel_ratios
        .map(|r_c| pt + base_shift * (1.0 - (r_c - 1.0) * params.dispersion_gain));
    (pts, f_edge, h_blur)
}

/// Evaluates parameterized power-law geometric Fresnel rim falloff and bipolar anisotropic glare `(f_fresnel, f_glare)`.
#[inline]
pub fn anisotropic_bipolar_rim_glare(
    sample: SdfSample2d,
    params: &LiquidGlassOpticalParams,
    light_angle_override: Option<f32>,
) -> (f32, f32) {
    let r_f = (params.fresnel_range_ratio * params.bevel_width_pt.max(EPS_MIN)).max(EPS_MIN);
    let base_geo = (1.0 + sample.distance / r_f + params.fresnel_hardness).clamp(0.0, 1.0);
    if base_geo <= 0.0 {
        return (0.0, 0.0);
    }
    let f_geo = base_geo
        .powf(params.fresnel_exponent.max(EPS_MIN))
        .clamp(0.0, 1.0);
    if sample.gradient.length_squared() <= EPS_MIN * EPS_MIN {
        return (f_geo, 0.0);
    }
    let phi = sample.gradient.y.atan2(sample.gradient.x);
    let theta_l = light_angle_override.unwrap_or(params.glare_angle_rad);
    let psi = (phi - std::f32::consts::FRAC_PI_4 + theta_l + std::f32::consts::PI)
        .rem_euclid(std::f32::consts::TAU)
        - std::f32::consts::PI;
    let is_opp = (psi > -std::f32::consts::PI && psi < 0.0) || psi >= std::f32::consts::FRAC_PI_2;
    let w_side = if is_opp {
        params.glare_lobe_gain * params.glare_opposite_lobe_ratio.max(0.0)
    } else {
        params.glare_lobe_gain
    };
    let u_ang = ((0.5 + 0.5 * (psi + psi).sin()) * w_side).max(0.0);
    let f_ang = u_ang
        .powf(0.1 + 2.0 * params.glare_convergence.clamp(0.0, 1.0))
        .clamp(0.0, 1.0);
    (f_geo, (f_geo * f_ang).clamp(0.0, 1.0))
}

/// Evaluates parameterized exponential SDF attenuation `exp(-|shifted_distance| / shadow_decay_length_pt) * shadow_max_opacity * intensity_scale`.
#[inline]
pub fn exponential_sdf_attenuation(
    shifted_distance: f32,
    params: &LiquidGlassOpticalParams,
    intensity_scale: f32,
) -> f32 {
    (-shifted_distance.abs() / params.shadow_decay_length_pt.max(EPS_MIN)).exp()
        * params.shadow_max_opacity.clamp(0.0, 1.0)
        * intensity_scale.clamp(0.0, 1.0)
}

/// Converts gamma-encoded sRGB `[r, g, b]` in `0.0..=1.0` to CIE D65 LCH `[L, C, H_deg]` via `glam::Mat3` SIMD.
pub fn srgb_to_cie_lch(rgb: [f32; 3]) -> [f32; 3] {
    let lin = Vec3::from_array(rgb.map(|c| {
        let v = c.clamp(0.0, 1.0);
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    }));
    let xyz = (SRGB_TO_XYZ_D65 * lin) / D65_WHITE;
    let [fx, fy, fz] = xyz.to_array().map(|t| {
        if t > 0.008_856 {
            t.cbrt()
        } else {
            (903.3 * t + 16.0) / 116.0
        }
    });
    let l = (116.0 * fy - 16.0).clamp(0.0, LCH_MAX_L);
    let (a, b) = (500.0 * (fx - fy), 200.0 * (fy - fz));
    let c = a.hypot(b);
    let h_deg = if c <= EPS_MIN {
        0.0
    } else {
        b.atan2(a).to_degrees().rem_euclid(360.0)
    };
    [l, c, h_deg]
}

/// Converts CIE D65 LCH `[L, C, H_deg]` back to gamma-encoded sRGB `[r, g, b]` clamped to `0.0..=1.0` via `glam::Mat3` SIMD.
pub fn cie_lch_to_srgb(lch: [f32; 3]) -> [f32; 3] {
    let (l, c) = (lch[0].clamp(0.0, LCH_MAX_L), lch[1].max(0.0));
    let (sin_h, cos_h) = lch[2].to_radians().sin_cos();
    let fy = (l + 16.0) / 116.0;
    let f_vec = [c * cos_h / 500.0 + fy, fy, fy - c * sin_h / 200.0].map(|u| {
        let u3 = u * u * u;
        if u3 > 0.008_856 {
            u3
        } else {
            ((116.0 * u - 16.0) / 903.3).max(0.0)
        }
    });
    let lin_rgb = (XYZ_D65_TO_SRGB * (Vec3::from_array(f_vec) * D65_WHITE)).to_array();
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

/// Dimensionless, shape-agnostic 2.5D optical surface evaluation for a single pixel (`pt`) on any 2D [`SdfSample2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GlassSurfaceSample {
    /// Anti-aliased boundary coverage alpha (`0.0..=1.0`).
    pub coverage: f32,
    /// Outward 3D unit dome surface normal `(nx, ny, nz)`.
    pub normal_3d: Vec3,
    /// Wavelength-dispersed 2D background sample coordinates `[p_red, p_green, p_blue]`.
    pub refracted_rgb_pts: [Vec2; 3],
    /// Normalized circular-arc convex dome elevation `sqrt(1 - (1 - s)^2)` in `0.0..=1.0`.
    pub dome_elevation: f32,
    /// Directional top-left key-light cosine `max(N · L_key, 0.0)` in `0.0..=1.0`.
    pub key_illumination: f32,
    /// Combined fifth-power Schlick-Fresnel perimeter reflectance, Blinn-Phong key specular rim, and cursor glint (`0.0..=1.0`).
    pub fresnel_specular: f32,
    /// Non-linear Snellius bevel edge refraction factor `f_edge` from [`snell_bevel_edge_factor`].
    pub edge_refraction_factor: f32,
    /// Sharp-to-blurred backdrop interpolation weight `h_blur` in `0.0..=1.0` from [`refract_bevel_chromatic_rgb`].
    pub blur_mix_weight: f32,
    /// Parameterized geometric Fresnel rim falloff factor `f_fresnel` in `0.0..=1.0` from [`anisotropic_bipolar_rim_glare`].
    pub fresnel_rim_factor: f32,
    /// Double-frequency bipolar anisotropic glare and opposite caustic factor `f_glare` in `0.0..=1.0` from [`anisotropic_bipolar_rim_glare`].
    pub bipolar_glare_factor: f32,
}

/// Evaluates the universal, shape-agnostic 2.5D optical surface properties ([`GlassSurfaceSample`]) at point `pt`.
pub fn evaluate_glass_surface_sample(
    pt: Vec2,
    sample: SdfSample2d,
    params: &LiquidGlassOpticalParams,
    cursor_pos: Option<Vec2>,
    proximity_radius: f32,
) -> GlassSurfaceSample {
    let coverage = ((1.0 - sample.distance) * 0.5).clamp(0.0, 1.0);
    let bevel_w = params.bevel_width_pt.max(EPS_MIN);
    let s = ((-sample.distance) / bevel_w).clamp(0.0, 1.0);
    let dome_elevation = (1.0 - (1.0 - s).powi(2)).max(0.0).sqrt();
    let normal_3d = dome_normal_3d_from_sdf(sample, bevel_w);
    let refracted_rgb_pts = refract_chromatic_rgb(
        pt,
        normal_3d,
        params.dome_thickness_pt,
        params.ior_dispersion_rgb,
    );
    const INV_SQRT3: f32 = 0.577_350_26;
    let key_light = vec3(-INV_SQRT3, -INV_SQRT3, INV_SQRT3);
    let key_illumination = normal_3d.dot(key_light).clamp(0.0, 1.0);
    let bevel_t = (1.0 - normal_3d.z.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let key_blinn = if bevel_t <= 1e-6 {
        0.0
    } else {
        normal_3d
            .dot((key_light + Vec3::Z).normalize_or(Vec3::Z))
            .clamp(0.0, 1.0)
            .powi(16)
            * bevel_t
    };
    let sharp_rim = (1.0 - (s * 4.0).clamp(0.0, 1.0)).powi(2);
    let prox = evaluate_schlick_fresnel_and_blinn_phong(
        pt,
        normal_3d,
        cursor_pos,
        proximity_radius,
        params.ior_glass,
    );
    let fresnel_specular =
        (sharp_rim * (0.25 + 0.75 * key_illumination) + key_blinn + prox * 0.5).clamp(0.0, 1.0);
    let (_, edge_refraction_factor, blur_mix_weight) =
        refract_bevel_chromatic_rgb(pt, sample, params);
    let (fresnel_rim_factor, bipolar_glare_factor) =
        anisotropic_bipolar_rim_glare(sample, params, None);

    GlassSurfaceSample {
        coverage,
        normal_3d,
        refracted_rgb_pts,
        dome_elevation,
        key_illumination,
        fresnel_specular,
        edge_refraction_factor,
        blur_mix_weight,
        fresnel_rim_factor,
        bipolar_glare_factor,
    }
}

/// Composes a dielectric Liquid Glass pixel in CIE D65 LCH space using [`GlassSurfaceSample`] and [`LiquidGlassOpticalParams`].
pub fn compose_dielectric_lch_pixel(
    sharp_rgb: [f32; 3],
    blur_rgb: [f32; 3],
    tint_rgba: [f32; 4],
    sample: &GlassSurfaceSample,
    params: &LiquidGlassOpticalParams,
    fresnel_gain: f32,
    glare_gain: f32,
) -> [f32; 4] {
    let mix3 = |a: [f32; 3], b: [f32; 3], t: f32| {
        (Vec3::from_array(a).lerp(Vec3::from_array(b), t.clamp(0.0, 1.0))).to_array()
    };
    let refr = mix3(sharp_rgb, blur_rgb, sample.blur_mix_weight);
    let base = mix3(
        refr,
        [tint_rgba[0], tint_rgba[1], tint_rgba[2]],
        tint_rgba[3] * params.base_tint_mix_scale,
    );
    let f_mix =
        (sample.fresnel_rim_factor * fresnel_gain * params.fresnel_mix_gain).clamp(0.0, 1.0);
    let f_g = (sample.bipolar_glare_factor * glare_gain).clamp(0.0, 1.0);
    let cov = sample.coverage.clamp(0.0, 1.0);
    if f_mix <= 1e-6 && f_g <= 1e-6 {
        return [base[0], base[1], base[2], cov];
    }
    let [l, c, h] = srgb_to_cie_lch(base);
    let after_f = if f_mix > 1e-6 {
        let lf =
            (l + params.fresnel_lch_lightness_boost * sample.fresnel_rim_factor * fresnel_gain)
                .clamp(0.0, LCH_MAX_L);
        mix3(base, cie_lch_to_srgb([lf, c, h]), f_mix)
    } else {
        base
    };
    let out = if f_g > 1e-6 {
        let lc = (l + params.glare_lch_lightness_boost * f_g).clamp(0.0, LCH_MAX_L);
        let cc = (c + params.glare_lch_chroma_boost * f_g).max(0.0);
        mix3(after_f, cie_lch_to_srgb([lc, cc, h]), f_g)
    } else {
        after_f
    };
    [
        out[0].clamp(0.0, 1.0),
        out[1].clamp(0.0, 1.0),
        out[2].clamp(0.0, 1.0),
        cov,
    ]
}
