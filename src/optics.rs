//! 3D Dome Normal, Exact 3D Vector Snellius Refraction (`glam::Vec3::refract`),
//! Chromatic Dispersion, and Physical Schlick-Fresnel Optics (`vitrea::optics`).
//!
//! ## Example
//!
//! ```
//! use glam::{vec2, vec3};
//! use vitrea::optics::{refract_chromatic_rgb, refract_ray_snell_3d, LiquidGlassOpticalParams};
//!
//! let params = LiquidGlassOpticalParams::default();
//! let pt = vec2(100.0, 100.0);
//! let tilted_normal = vec3(0.70710677, 0.0, 0.70710677);
//!
//! let refracted = refract_ray_snell_3d(pt, tilted_normal, params.dome_thickness_pt, params.ior_glass);
//! assert!(refracted.x < pt.x);
//!
//! let [r, g, b] = refract_chromatic_rgb(pt, tilted_normal, params.dome_thickness_pt, params.ior_dispersion_rgb);
//! assert!((b - pt).length() > (g - pt).length() && (g - pt).length() > (r - pt).length());
//! ```

use crate::sdf::SdfSample2d;
use glam::{vec2, vec3, Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// Normative optical parameters for a 3D Liquid Glass lens (`ior_glass = 1.48`).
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
        }
    }
}

/// Evaluates the universal 3D outward unit surface normal `N(p) = (nx, ny, nz)`
/// from any 2D `SdfSample2d { distance, gradient }`.
pub fn dome_normal_3d_from_sdf(sample: SdfSample2d, bevel_width: f32) -> Vec3 {
    let w = bevel_width.max(1e-4);
    let s = ((-sample.distance) / w).clamp(0.0, 1.0);
    let smooth = s * s * (3.0 - 2.0 * s);
    let theta = smooth * std::f32::consts::FRAC_PI_2;
    let g_len = sample.gradient.length();
    let g = if g_len > 1e-6 { sample.gradient / g_len } else { Vec2::ZERO };
    if g_len <= 1e-6 {
        return Vec3::Z;
    }
    vec3(g.x * theta.cos(), g.y * theta.cos(), theta.sin()).normalize_or(Vec3::Z)
}

/// Refracts a 2D screen point `pt` through a curved glass dome with 3D surface normal `normal_3d`,
/// thickness `thickness`, and refractive index `ior` using `glam::Vec3::refract(Vec3::NEG_Z, normal_3d, 1.0 / ior)` (`REQ-016-02.1`).
pub fn refract_ray_snell_3d(pt: Vec2, normal_3d: Vec3, thickness: f32, ior: f32) -> Vec2 {
    let n = normal_3d.normalize_or(Vec3::Z);
    let eta = 1.0 / ior.max(1.0);
    let incident = Vec3::NEG_Z;
    let transmitted = incident.refract(n, eta);
    if transmitted == Vec3::ZERO {
        // Total Internal Reflection fallback
        let reflected = incident.reflect(n);
        return pt + vec2(reflected.x, reflected.y) * thickness;
    }
    let tz = (-transmitted.z).max(0.25);
    pt + vec2(transmitted.x / tz, transmitted.y / tz) * thickness
}

/// Evaluates chromatic dispersion across Red, Green, and Blue wavelengths (`ior_rgb = [1.474, 1.480, 1.488]`).
pub fn refract_chromatic_rgb(pt: Vec2, normal_3d: Vec3, thickness: f32, ior_rgb: [f32; 3]) -> [Vec2; 3] {
    [
        refract_ray_snell_3d(pt, normal_3d, thickness, ior_rgb[0]),
        refract_ray_snell_3d(pt, normal_3d, thickness, ior_rgb[1]),
        refract_ray_snell_3d(pt, normal_3d, thickness, ior_rgb[2]),
    ]
}

/// Evaluates the physical Schlick-Fresnel fifth-power reflectance `F(cos_theta) = F0 + (1 - F0) * (1 - cos_theta)^5`
/// combined with 3D point-light Blinn-Phong specular proximity glint.
pub fn evaluate_schlick_fresnel_and_blinn_phong(
    vertex_pos: Vec2,
    normal_3d: Vec3,
    cursor_pos: Option<Vec2>,
    proximity_radius: f32,
    ior: f32,
) -> f32 {
    let n = normal_3d.normalize_or(Vec3::Z);
    let n_eff = ior.max(1.0);
    let f0_root = (n_eff - 1.0) / (n_eff + 1.0);
    let f0 = f0_root * f0_root;
    let cos_theta = n.z.clamp(0.0, 1.0);
    let one_minus_cos = 1.0 - cos_theta;
    let schlick_fresnel = f0 + (1.0 - f0) * one_minus_cos.powi(5);

    let Some(c_pos) = cursor_pos else {
        return schlick_fresnel.clamp(0.0, 1.0);
    };
    let delta = c_pos - vertex_pos;
    let dist_sq = delta.length_squared();
    let r_prox = proximity_radius.max(1.0);
    let atten = 1.0 / (1.0 + dist_sq / (r_prox * r_prox));
    let z_l = r_prox * 0.5;
    let light_dir = vec3(delta.x, delta.y, z_l).normalize_or(Vec3::Z);
    let half_vec = (light_dir + Vec3::Z).normalize_or(Vec3::Z);
    let n_dot_l = (n.x * light_dir.x + n.y * light_dir.y).clamp(0.0, 1.0);
    let spec_blinn = n.dot(half_vec).clamp(0.0, 1.0).powi(8) * (1.0 - cos_theta);
    (atten * (schlick_fresnel * (0.5 + 0.5 * n_dot_l) + spec_blinn)).clamp(0.0, 1.0)
}
