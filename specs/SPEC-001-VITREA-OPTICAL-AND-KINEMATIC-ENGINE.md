# SPEC-001: `vitrea` UI-Agnostic 2D/3D Liquid Glass Optical & Kinematic Math Engine (`v0.1.0`)

| Attribute | Specification Value |
| :--- | :--- |
| **Document ID** | SPEC-001 |
| **Document Title** | `vitrea` UI-Agnostic 2D/3D Liquid Glass Optical & Kinematic Math Engine |
| **Status** | Accepted / Normative |
| **Target Host** | Standalone crate `vitrea` (`D:\Programmeren\vitrea`, Rust 1.80+) |
| **Normative Standards** | `GL-1015` (De Verankeringswet), ISO/IEC/IEEE 42010:2011 (Model-Controller Purity), `SPEC-016` (`egui-macview`) |

---

## 1. Architectural & Purity Invariants (`REQ-VITREA-00`)

1. **Zero UI-Framework Coupling & Zero Dependency Bloat (`REQ-VITREA-00.1`):**
   - `vitrea` depends **exclusively** on `glam` and `serde`.
   - `vitrea` SHALL NOT contain widget-specific structs (`RosetteOpticalScene`, `RosetteCushionSpec`, `render_rosette_liquid_glass_rgba`), dark/light-mode branches (`is_light_mode`), or hardcoded UI color literals (`0.895`, `0.215`, `0.955`).
2. **Code Quality Gates (`REQ-VITREA-00.2`):**
   - `#![forbid(unsafe_code, dead_code)]`, `#![deny(missing_docs)]`.
   - Every source file SHALL remain strictly below `< 400` eSLOC and `< 599` physical lines with zero single-line semicolon cramming.

---

## 2. Universal 2.5D Per-Pixel Surface Evaluator (`GlassSurfaceSample` & `evaluate_glass_surface_sample`, `REQ-VITREA-05`)

1. **Public Types & Signature (`REQ-VITREA-05.1`):**
   - Exposed in `vitrea::optics` and re-exported at the crate root `vitrea`:
     - `pub struct GlassSurfaceSample { pub coverage: f32, pub normal_3d: Vec3, pub refracted_rgb_pts: [Vec2; 3], pub dome_elevation: f32, pub key_illumination: f32, pub fresnel_specular: f32 }`
     - `pub fn evaluate_glass_surface_sample(pt: Vec2, sample: SdfSample2d, params: &LiquidGlassOpticalParams, cursor_pos: Option<Vec2>, proximity_radius: f32) -> GlassSurfaceSample`
2. **Mathematical Invariants (`REQ-VITREA-05.2`):**
   - **Boundary Coverage:** `coverage = ((1.0 - sample.distance) / 2.0).clamp(0.0, 1.0)` (`distance <= -1.0 -> 1.0`, `distance == 0.0 -> 0.5`, `distance >= 1.0 -> 0.0`).
   - **Normalized Bevel Progress & Circular Dome Elevation:**
     - `s = (-sample.distance / params.bevel_width_pt.max(1e-4)).clamp(0.0, 1.0)`
     - `dome_elevation = (1.0 - (1.0 - s).powi(2)).max(0.0).sqrt()` in `[0.0, 1.0]` (`0.0` on exterior/boundary `d >= 0.0`, monotonically increasing across the bevel `[-bevel_width_pt, 0.0]`, and `1.0` on the interior plateau `d <= -bevel_width_pt`).
   - **3D Unit Normal & Chromatic Snellius Refraction:**
     - `normal_3d = dome_normal_3d_from_sdf(sample, params.bevel_width_pt)` with `||normal_3d||_2 = 1.0`.
     - `refracted_rgb_pts = refract_chromatic_rgb(pt, normal_3d, params.dome_thickness_pt, params.ior_dispersion_rgb)`:
       - On the curved bevel (`-bevel_width_pt < d < 0.0`), wavelength dispersion satisfies `||p_B - pt||_2 > ||p_G - pt||_2 > ||p_R - pt||_2 > 0.0`.
       - On the flat interior plateau (`d <= -bevel_width_pt`, where `normal_3d == Vec3::Z`), shift is identically zero (`p_R == pt`, `p_G == pt`, `p_B == pt`).
   - **Directional Key Light & Dielectric Rim Specular:**
     - `L_key = normalize(-1.0, -1.0, 1.0)`, `key_illumination = normal_3d.dot(L_key).clamp(0.0, 1.0)`.
     - `fresnel_specular` combines the outer rim pulse `(1.0 - (s * 4.0).clamp(0.0, 1.0)).powi(2) * (0.25 + 0.75 * key_illumination)`, the Blinn-Phong half-vector reflection `(normal_3d.dot(H_key)).clamp(0.0, 1.0).powi(16) * (1.0 - normal_3d.z.clamp(0.0, 1.0))`, and `0.5 * evaluate_schlick_fresnel_and_blinn_phong(pt, normal_3d, cursor_pos, proximity_radius, params.ior_glass)`, clamped to `[0.0, 1.0]`.
   - **Universal Shape-Family Generalization (`REQ-VITREA-05.3`):**
     - Works identically across all 4 SDF primitive families (`sdf_rounded_capsule_sample`, `sdf_annular_rounded_sector_sample`, `sdf_curved_stadium_arc_sample`, `sdf_closed_polyline_sample`).

---

## 3. Parameterized Non-Linear Bevel Refraction, Bipolar Anisotropic Rim Glare, Exponential SDF Attenuation & CIE D65 LCH Colorimetry (`REQ-VITREA-06`)

1. **Extended `LiquidGlassOpticalParams` & `GlassSurfaceSample` (`REQ-VITREA-06.1`):**
   - `LiquidGlassOpticalParams` adds configurable physical and colorimetric fields (`bevel_angle_exponent = 2.0`, `refraction_depth_factor = 1.4`, `chromatic_channel_ratios = [0.98, 1.00, 1.02]`, `dispersion_gain = 7.0`, `blur_transition_exponent = 0.5`, `fresnel_range_ratio = 1.5`, `fresnel_hardness = 0.20`, `fresnel_exponent = 5.0`, `fresnel_lch_lightness_boost = 20.0`, `fresnel_mix_gain = 0.70`, `glare_angle_rad = -FRAC_PI_4`, `glare_lobe_gain = 1.2`, `glare_opposite_lobe_ratio = 0.80`, `glare_convergence = 0.50`, `glare_lch_lightness_boost = 150.0`, `glare_lch_chroma_boost = 30.0`, `base_tint_mix_scale = 0.80`, `shadow_decay_length_pt = 12.5`, `shadow_max_opacity = 0.60`).
   - `GlassSurfaceSample` adds `pub edge_refraction_factor: f32`, `pub blur_mix_weight: f32`, `pub fresnel_rim_factor: f32`, and `pub bipolar_glare_factor: f32`.
2. **Public Parameter-Driven Functions in `vitrea::optics` & Re-Exported at Crate Root (`REQ-VITREA-06.2`):**
   - `pub fn snell_bevel_edge_factor(distance: f32, params: &LiquidGlassOpticalParams) -> (f32, f32)`
   - `pub fn refract_bevel_chromatic_rgb(pt: Vec2, sample: SdfSample2d, params: &LiquidGlassOpticalParams) -> ([Vec2; 3], f32, f32)`
   - `pub fn anisotropic_bipolar_rim_glare(sample: SdfSample2d, params: &LiquidGlassOpticalParams, light_angle_override: Option<f32>) -> (f32, f32)`
   - `pub fn exponential_sdf_attenuation(shifted_distance: f32, params: &LiquidGlassOpticalParams, intensity_scale: f32) -> f32`
   - `pub fn srgb_to_cie_lch(rgb: [f32; 3]) -> [f32; 3]`
   - `pub fn cie_lch_to_srgb(lch: [f32; 3]) -> [f32; 3]`
   - `pub fn compose_dielectric_lch_pixel(sharp_rgb: [f32; 3], blur_rgb: [f32; 3], tint_rgba: [f32; 4], sample: &GlassSurfaceSample, params: &LiquidGlassOpticalParams, fresnel_gain: f32, glare_gain: f32) -> [f32; 4]`
3. **Normative COTS Tests (`REQ-VITREA-06.3`):**
   - `tc_bevel_refraction_vanishes_on_plateau_and_peaks_at_rim`
   - `tc_bipolar_glare_produces_primary_and_opposite_caustic_lobes`
   - `tc_cie_lch_roundtrip_and_dielectric_pixel_composition`

---

## 4. Energy Efficiency, Fast-Path Algebraic Specialization & Compactness Invariants (`REQ-VITREA-07`)

1. **Zero Redundant Transcendentals & Algebraic Fast Paths (`REQ-VITREA-07.1`):**
   - `dome_normal_3d_from_sdf` short-circuits to `Vec3::Z` on the flat interior plateau (`-sample.distance >= bevel_width`) without trigonometric or normalization calls.
   - `refract_chromatic_rgb` short-circuits to `[pt, pt, pt]` when `normal_3d == Vec3::Z`.
   - `snell_bevel_edge_factor` reuses `sin_i = x_r^p` directly in Snell's law (`sin_t = sin_i / eta`) instead of recomputing `theta_i.sin()`, and specializes common exponents (`0.5 -> sqrt`, `1.0 -> identity`, `2.0 -> square`, `5.0 -> powi(5)`).
   - `compose_dielectric_lch_pixel` short-circuits CIE D65 LCH forward/inverse transforms when both Fresnel and glare mix weights are zero.
   - `sdf_curved_stadium_arc_sample` computes its distance and analytical outward unit gradient from a single centerline arc projection (`1` projection instead of `5` finite-difference evaluations).
2. **Crate-Wide Compactness Budget (`REQ-VITREA-07.2`):**
   - Total effective statement lines of code (`eSLOC`, excluding blank lines, comments, attributes, and standalone closing braces) across all 5 production files in `src/` SHALL remain strictly below `600` total eSLOC, with every individual `.rs` file strictly below `260` eSLOC (`tc_vitrea_07_energy_efficient_fast_paths_and_compact_codebase_budget`).
