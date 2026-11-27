//! # `vitrea`
//!
//! UI-agnostic 2D/3D Signed Distance Field (SDF), Snellius 3D Vector Refraction,
//! Chromatic Dispersion, Schlick-Fresnel Reflectance, Closed-Polyline Contour SDF,
//! Star-Convex Meniscus Tessellation, and Area-Preserving Viscous Droplet Kinematics Engine.
//!
//! `vitrea` provides the standalone **Model & Controller (MC)** mathematics for 3D Liquid Glass
//! optics and viscous control surfaces. It depends exclusively on [`glam`] and [`serde`], making
//! it directly reusable across immediate-mode GUI toolkits (`egui`), custom 2D/3D vector canvases,
//! and GPU/CPU renderer backends without pulling in UI framework dependencies.
//!
//! ## Core Pipeline
//!
//! 1. **Evaluate 2D SDF + Outward Unit Gradient ([`sdf::SdfSample2d`]):**
//!    Use [`sdf_rounded_capsule_sample`], [`sdf_annular_rounded_sector_sample`],
//!    [`sdf_curved_stadium_arc_sample`], or [`sdf_closed_polyline_sample`], and combine primitives
//!    with [`sdf_smooth_union_with_grad`].
//! 2. **Lift 2D SDF into a 3D Unit Dome Surface Normal ([`dome_normal_3d_from_sdf`]):**
//!    Maps the boundary bevel interval `[-bevel_width, 0]` through a smooth Hermite dome profile
//!    into an outward unit vector `N(p) = (nx, ny, nz)` with `||N(p)|| = 1`.
//! 3. **Refract Rays & Evaluate Schlick-Fresnel Rim Lighting ([`optics`]):**
//!    Trace incident `-Z` view rays through the 3D glass dome via [`refract_ray_snell_3d`] or
//!    wavelength-dispersed [`refract_chromatic_rgb`], and compute fifth-power dielectric rim
//!    reflectance via [`evaluate_schlick_fresnel_and_blinn_phong`].
//! 4. **Apply Area-Preserving Viscous Droplet Kinematics ([`kinematics`]):**
//!    Deform interactive glass droplets under velocity stretch and press squash via
//!    [`deform_viscous_droplet_point`] while preserving 2D surface area (`det(J) = 1.0`).
//!
//! ## End-to-End Recipe: Building a Refractive Liquid-Glass UI Renderer
//!
//! Whether you are building a spatial/glassmorphic UI toolkit in `egui`, `wgpu`, `vello`, or a
//! custom 2D/3D vector canvas, `vitrea` acts as the deterministic **Model & Controller (MC)** core.
//! Your **View / Renderer** layer connects to `vitrea` in five steps:
//!
//! | Step | Renderer / View Action | `vitrea` Function / Type |
//! | :--- | :--- | :--- |
//! | **1. Shape & Metaball SDF** | Evaluate the 2D signed distance `d(p)` and outward unit gradient `∇d(p)` at each rim vertex or pixel sample of a capsule, annular radial sector, curved stadium arc, or flattened Bézier glyph contour. Merge adjacent controls into a single liquid surface when they approach within `meniscus_merge_k_pt`. | [`sdf_rounded_capsule_sample`], [`sdf_annular_rounded_sector_sample`], [`sdf_curved_stadium_arc_sample`], [`sdf_closed_polyline_sample`], [`sdf_smooth_union_with_grad`] |
//! | **2. 3D Convex Dome Normal** | Lift the 2D boundary distance `d(p) in [-bevel_width_pt, 0]` into a 3D unit surface normal `N(p) = (nx, ny, nz)`. The flat interior (`d(p) <= -bevel_width_pt`) points straight toward the viewer (`+Z`), while the bevel curves smoothly down to the perimeter (`nz -> 0`). | [`dome_normal_3d_from_sdf`] |
//! | **3. Snellius Backdrop Refraction & Chromatic Dispersion** | Sample your blurred vibrancy backdrop texture at the refracted 2D coordinates `[uv_R, uv_G, uv_B]` instead of the raw screen coordinate `pt`. Blue light (`eta_B = 1.488`) bends slightly further inward than red light (`eta_R = 1.474`), creating physical prismatic dispersion along curved glass edges. | [`refract_ray_snell_3d`], [`refract_chromatic_rgb`], [`LiquidGlassOpticalParams`] |
//! | **4. Schlick-Fresnel Rim & Cursor Proximity Glint** | Compute the additive specular rim intensity at each perimeter vertex. Grazing angles (`nz -> 0`) naturally brighten via fifth-power dielectric Schlick-Fresnel reflectance, modulated by a 3D point light tracking the pointer position. | [`evaluate_schlick_fresnel_and_blinn_phong`] |
//! | **5. Meniscus Bridge & Viscous Droplet Morphing** | When adjacent buttons or radial segments swell toward each other, triangulate the concave hourglass bridge between them into an indexed triangle fan, and deform moving selection pills or thumbs with area-preserving Squash & Stretch (`det(J) = 1.0`). | [`tessellate_meniscus_bridge`], [`MeniscusMesh2d`], [`deform_viscous_droplet_point`], [`DualSpringMorphController`] |
//!
//! ## Classical Physics & Mathematical Foundations
//!
//! All algorithms in `vitrea` are clean-room implementations of classical optics, differential
//! geometry, and continuum mechanics:
//!
//! - **Vector Snell's Law (1621):** 3D incident ray refraction `I.refract(N, eta_1 / eta_2)` with
//!   exact Total Internal Reflection (TIR) reflection fallback (`I.reflect(N)`).
//! - **Fresnel Equations (1821) & Schlick's Approximation (1994):** Unpolarized dielectric
//!   reflectance `F(cos_theta) = F0 + (1 - F0) * (1 - cos_theta)^5` with `F0 = ((eta - 1) / (eta + 1))^2`.
//! - **Blinn-Phong Halfway-Vector Specular Highlight (1977):** Distance-attenuated 3D point-light
//!   specular glint `max(N · H, 0)^8` gated to curved bevel normals.
//! - **Signed Distance Fields & C1 Polynomial Smooth Minimum (Inigo Quilez, 2008–2020):** Exact
//!   2D Euclidean SDF primitives and chain-rule gradient blending.
//! - **Incompressible 2D Continuum Mechanics (`det(J) = 1.0`):** Isochoric longitudinal stretch
//!   `lambda_parallel` and transverse compression `lambda_perp = 1 / lambda_parallel`.
//!
//! ## Quick Start Example
//!
//! ```
//! use glam::vec2;
//! use vitrea::{
//!     dome_normal_3d_from_sdf, evaluate_schlick_fresnel_and_blinn_phong,
//!     refract_chromatic_rgb, sdf_rounded_capsule_sample, LiquidGlassOpticalParams,
//! };
//!
//! let params = LiquidGlassOpticalParams::default();
//! let pt = vec2(136.0, 100.0);
//!
//! // 1. Sample 2D capsule SDF and gradient near the right inner rim
//! let sample = sdf_rounded_capsule_sample(pt, vec2(100.0, 100.0), vec2(40.0, 20.0), 12.0);
//! assert!(sample.distance < 0.0);
//!
//! // 2. Lift into a 3D unit dome surface normal
//! let normal = dome_normal_3d_from_sdf(sample, params.bevel_width_pt);
//! assert!((normal.length() - 1.0).abs() < 1e-4);
//!
//! // 3. Compute RGB chromatic dispersion sample points
//! let [p_r, p_g, p_b] = refract_chromatic_rgb(
//!     pt,
//!     normal,
//!     params.dome_thickness_pt,
//!     params.ior_dispersion_rgb,
//! );
//! assert!((p_b - pt).length() > (p_g - pt).length());
//! assert!((p_g - pt).length() > (p_r - pt).length());
//!
//! // 4. Evaluate Schlick-Fresnel rim reflectance + proximity light glint
//! let rim = evaluate_schlick_fresnel_and_blinn_phong(
//!     pt,
//!     normal,
//!     Some(vec2(148.0, 96.0)),
//!     72.0,
//!     params.ior_glass,
//! );
//! assert!((0.0..=1.0).contains(&rim));
//! ```

#![forbid(unsafe_code, dead_code)]
#![deny(missing_docs)]

pub mod kinematics;
pub mod optics;
/// Tahoe `QuartzCore` (`default.metallib` / `CA::ColorMatrix`) 5-Sublayer Optics & Colorimetry.
pub mod optics_tahoe;
pub mod sdf;

pub use glam::{Vec2 as GlamVec2, Vec3 as GlamVec3};
pub use kinematics::{
    deform_viscous_droplet_point, DualSpringMorphController, ViscousSpringState2d,
};
pub use optics::{
    anisotropic_bipolar_rim_glare, apply_sublayer1_vibrant_color_matrix,
    apply_sublayer3_screen_fill, apply_ycc_color_matrix_3x4, cie_lch_to_srgb,
    compose_dielectric_lch_pixel, dome_normal_3d_from_sdf, evaluate_glass_surface_sample,
    evaluate_piecewise_blur_opacity, evaluate_schlick_fresnel_and_blinn_phong,
    evaluate_sublayer4_5_rim_highlights, exponential_sdf_attenuation,
    luminance_damped_edge_bleed_weight, quarter_circle_refraction_disp,
    refract_bevel_chromatic_rgb, refract_chromatic_rgb, refract_ray_snell_3d,
    snell_bevel_edge_factor, srgb_to_cie_lch, ycc_composite_color_matrix, GlassSurfaceSample,
    LiquidGlassOpticalParams,
};
pub use sdf::{
    gaussian_erf_shadow_mask, sdf_annular_rounded_sector_sample, sdf_closed_polyline_sample,
    sdf_curved_stadium_arc_sample, sdf_rounded_capsule_sample, sdf_smooth_intersect_with_grad,
    sdf_smooth_subtract_with_grad, sdf_smooth_union_with_grad, sdf_supercircle_sample,
    tessellate_meniscus_bridge, MeniscusMesh2d, SdfSample2d,
};
