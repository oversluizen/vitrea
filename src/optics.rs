//! 3D Dome Normal, Exact 3D Vector Snellius Refraction (`glam::Vec3::refract`),
//! Parameterized Non-Linear Bevel Refraction, Bipolar Anisotropic Rim Glare,
//! CIE D65 LCH Colorimetry, and Physical Schlick-Fresnel Optics (`vitrea::optics`).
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
//! let refracted = refract_ray_snell_3d(pt, tilted_normal, params.dome_thickness_pt, params.ior_glass);
//! assert!(refracted.x < pt.x);
//! let [r, g, b] = refract_chromatic_rgb(pt, tilted_normal, params.dome_thickness_pt, params.ior_dispersion_rgb);
//! assert!((b - pt).length() > (g - pt).length() && (g - pt).length() > (r - pt).length());
//! ```

pub use crate::optics_step9::{
    anisotropic_bipolar_rim_glare, cie_lch_to_srgb, compose_dielectric_lch_pixel,
    exponential_sdf_attenuation, refract_bevel_chromatic_rgb, snell_bevel_edge_factor,
    srgb_to_cie_lch,
};
use crate::sdf::SdfSample2d;
use glam::{vec2, vec3, Vec2, Vec3};
use serde::{Deserialize, Serialize};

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

/// Evaluates the universal 3D outward unit surface normal `N(p) = (nx, ny, nz)`
/// from any 2D `SdfSample2d { distance, gradient }`, with a zero-trig fast-path on the interior plateau.
#[inline]
pub fn dome_normal_3d_from_sdf(sample: SdfSample2d, bevel_width: f32) -> Vec3 {
    let w = bevel_width.max(1e-4);
    if sample.distance <= -w {
        return Vec3::Z;
    }
    let g_len_sq = sample.gradient.length_squared();
    if g_len_sq <= 1e-12 {
        return Vec3::Z;
    }
    let s = ((-sample.distance) / w).clamp(0.0, 1.0);
    let smooth = s * s * (3.0 - 2.0 * s);
    let (sin_t, cos_t) = (smooth * std::f32::consts::FRAC_PI_2).sin_cos();
    let g = sample.gradient * g_len_sq.sqrt().recip();
    vec3(g.x * cos_t, g.y * cos_t, sin_t).normalize_or(Vec3::Z)
}

/// Refracts a 2D screen point `pt` through a curved glass dome with 3D surface normal `normal_3d`,
/// thickness `thickness`, and refractive index `ior` using `glam::Vec3::refract(Vec3::NEG_Z, normal_3d, 1.0 / ior)`.
#[inline]
pub fn refract_ray_snell_3d(pt: Vec2, normal_3d: Vec3, thickness: f32, ior: f32) -> Vec2 {
    if normal_3d.x == 0.0 && normal_3d.y == 0.0 {
        return pt;
    }
    let n = normal_3d.normalize_or(Vec3::Z);
    let incident = Vec3::NEG_Z;
    let transmitted = incident.refract(n, 1.0 / ior.max(1.0));
    if transmitted == Vec3::ZERO {
        let reflected = incident.reflect(n);
        return pt + vec2(reflected.x, reflected.y) * thickness;
    }
    let tz = (-transmitted.z).max(0.25);
    pt + vec2(transmitted.x, transmitted.y) * (thickness / tz)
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
    [
        refract_ray_snell_3d(pt, normal_3d, thickness, ior_rgb[0]),
        refract_ray_snell_3d(pt, normal_3d, thickness, ior_rgb[1]),
        refract_ray_snell_3d(pt, normal_3d, thickness, ior_rgb[2]),
    ]
}

/// Evaluates the physical Schlick-Fresnel fifth-power reflectance `F(cos_theta) = F0 + (1 - F0) * (1 - cos_theta)^5`
/// combined with 3D point-light Blinn-Phong specular proximity glint.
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
    let f0_root = (n_eff - 1.0) / (n_eff + 1.0);
    let f0 = f0_root * f0_root;
    let cos_theta = n.z.clamp(0.0, 1.0);
    let one_minus_cos = 1.0 - cos_theta;
    let schlick_fresnel = f0 + (1.0 - f0) * one_minus_cos.powi(5);

    let Some(c_pos) = cursor_pos else {
        return schlick_fresnel.clamp(0.0, 1.0);
    };
    let delta = c_pos - vertex_pos;
    let r_prox = proximity_radius.max(1.0);
    let atten = 1.0 / (1.0 + delta.length_squared() / (r_prox * r_prox));
    let light_dir = vec3(delta.x, delta.y, r_prox * 0.5).normalize_or(Vec3::Z);
    let half_vec = (light_dir + Vec3::Z).normalize_or(Vec3::Z);
    let n_dot_l = (n.x * light_dir.x + n.y * light_dir.y).clamp(0.0, 1.0);
    let spec_blinn = n.dot(half_vec).clamp(0.0, 1.0).powi(8) * one_minus_cos;
    (atten * (schlick_fresnel * (0.5 + 0.5 * n_dot_l) + spec_blinn)).clamp(0.0, 1.0)
}

/// Dimensionless, shape-agnostic 2.5D optical surface evaluation for a single pixel (`pt`)
/// on any 2D [`SdfSample2d`] contour (capsules, annular pebbles, stadium arcs, spheres, or glyph paths).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GlassSurfaceSample {
    /// Anti-aliased boundary coverage alpha (`0.0..=1.0`, smooth 1px transition across `sample.distance in [-1.0, +1.0]`).
    pub coverage: f32,
    /// Outward 3D unit dome surface normal `(nx, ny, nz)` from [`dome_normal_3d_from_sdf`].
    pub normal_3d: Vec3,
    /// Wavelength-dispersed 2D background sample coordinates `[p_red, p_green, p_blue]` from [`refract_chromatic_rgb`].
    pub refracted_rgb_pts: [Vec2; 3],
    /// Normalized circular-arc convex dome elevation `sqrt(1 - (1 - s)^2)` in `0.0..=1.0`.
    pub dome_elevation: f32,
    /// Directional top-left key-light cosine `max(N · L_key, 0.0)` in `0.0..=1.0`.
    pub key_illumination: f32,
    /// Combined fifth-power Schlick-Fresnel perimeter reflectance, Blinn-Phong key specular rim, and cursor proximity glint (`0.0..=1.0`).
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

/// Evaluates the universal, shape-agnostic 2.5D optical surface properties ([`GlassSurfaceSample`])
/// at point `pt` for any [`SdfSample2d`] without UI-specific colors or appearance branches.
///
/// ## Example
///
/// ```
/// use glam::vec2;
/// use vitrea::{evaluate_glass_surface_sample, sdf_rounded_capsule_sample, LiquidGlassOpticalParams};
///
/// let params = LiquidGlassOpticalParams::default();
/// let pt = vec2(137.0, 100.0);
/// let sdf = sdf_rounded_capsule_sample(pt, vec2(100.0, 100.0), vec2(40.0, 20.0), 12.0);
/// let surface = evaluate_glass_surface_sample(pt, sdf, &params, Some(vec2(148.0, 96.0)), 72.0);
/// assert!((surface.normal_3d.length() - 1.0).abs() < 1e-4);
/// assert!(surface.dome_elevation > 0.0 && surface.dome_elevation < 1.0);
/// ```
pub fn evaluate_glass_surface_sample(
    pt: Vec2,
    sample: SdfSample2d,
    params: &LiquidGlassOpticalParams,
    cursor_pos: Option<Vec2>,
    proximity_radius: f32,
) -> GlassSurfaceSample {
    let coverage = ((1.0 - sample.distance) * 0.5).clamp(0.0, 1.0);
    let bevel_w = params.bevel_width_pt.max(1e-4);
    let s = ((-sample.distance) / bevel_w).clamp(0.0, 1.0);
    let one_minus_s = 1.0 - s;
    let dome_elevation = (1.0 - one_minus_s * one_minus_s).max(0.0).sqrt();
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
        let half_key = (key_light + Vec3::Z).normalize_or(Vec3::Z);
        normal_3d.dot(half_key).clamp(0.0, 1.0).powi(16) * bevel_t
    };
    let sharp_rim = (1.0 - (s * 4.0).clamp(0.0, 1.0)).powi(2);
    let prox_fresnel = evaluate_schlick_fresnel_and_blinn_phong(
        pt,
        normal_3d,
        cursor_pos,
        proximity_radius,
        params.ior_glass,
    );
    let fresnel_specular =
        (sharp_rim * (0.25 + 0.75 * key_illumination) + key_blinn + prox_fresnel * 0.5)
            .clamp(0.0, 1.0);
    let (_bevel_rgb, edge_refraction_factor, blur_mix_weight) =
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
