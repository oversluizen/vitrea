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

## 4. Exact Mathematical Identity Equivalence, `glam::Mat3` SIMD Colorimetry & 4-File Compactness (`REQ-VITREA-07`)

1. **Exact Mathematical Equivalence & SIMD Matrix Colorimetry (`REQ-VITREA-07.1`):**
   - All optical and colorimetric functions reside in a single unified `src/optics.rs` module (so `src/` contains only `lib.rs`, `sdf.rs`, `optics.rs`, `kinematics.rs`).
   - `srgb_to_cie_lch` and `cie_lch_to_srgb` use `glam::Mat3` SIMD matrix multiplication for the CIE D65 linear-RGB <-> XYZ transforms and match textbook scalar reference equations within `< 1e-6`.
   - `snell_bevel_edge_factor` reuses `sin_i = x_r.powf(p)` directly in Snell's law (`sin_t = sin_i / eta`), matching `theta_i.sin() / eta` within `< 1e-6` with zero approximations.
2. **Crate-Wide Compactness Budget (`REQ-VITREA-07.2`):**
   - Total effective statement lines of code (`eSLOC`, excluding blank lines, comments, attributes, and standalone closing braces) across all 4 production files in `src/` SHALL remain strictly below `795` total eSLOC, and every file strictly `< 400` eSLOC and `< 599` physical lines (`tc_vitrea_07_energy_efficient_fast_paths_and_compact_codebase_budget`).

---

## 5. Exact `QuartzCore` (`glass_background_base`) Quarter-Circle Meniscus Refraction, `CA::ColorMatrix::set_ycc_composite`, Luminance-Damped Edge Bleed & 2D 60 Hz Viscous Spring Kinematics (`REQ-VITREA-08`)

1. **Exact Quarter-Circle Meniscus Lens Profile (`REQ-VITREA-08.1`):**
   - Disassembled from Apple's `glass_background_base` (`QuartzCore.framework/Resources/default.metallib` AIR64 v28 `qc_mod_3.ll` lines 235–242):
   - `pub fn quarter_circle_refraction_disp(d_in: f32, amount: f32, inv_height: f32) -> f32` evaluates:
     $$t = \text{clamp}(d_{\text{in}} \cdot \text{inv\_height},\, 0.0,\, 1.0), \quad c(t) = \text{clamp}\left(\sqrt{\max((2.0 - t) \cdot t,\, 0.0)},\, 0.0,\, 1.0\right), \quad \text{disp} = \text{amount} \cdot (1.0 - c(t))$$
2. **Exact `CA::ColorMatrix::set_ycc_composite` `3×4` Color Matrix & Evaluator (`REQ-VITREA-08.2`):**
   - Disassembled from `CA::ColorMatrix::set_ycc_composite(float white, float black, float sat, float const* premul_fill_rgba)` (`0x7ff8192168a2`) and `CA::OGL::GlassBackgroundFilter::render` (`0x7ff819220774`):
   - `pub fn ycc_composite_color_matrix(white: f32, black: f32, saturation: f32, premul_fill_rgba: [f32; 4]) -> [[f32; 4]; 3]`
   - `pub fn apply_ycc_color_matrix_3x4(rgb: [f32; 3], matrix_3x4: [[f32; 4]; 3]) -> [f32; 3]`
3. **Luminance-Damped Edge Bleed Weight (`(1 - luma)^4`, `REQ-VITREA-08.3`):**
   - Disassembled from `glass_background_base` (`qc_mod_3.ll` lines 509–536):
   - `pub fn luminance_damped_edge_bleed_weight(face_rgb: [f32; 3], d_in: f32, bleed_dist_pt: f32, bleed_opacity: f32, darken_blend: bool) -> f32` evaluates BT.709 luminance `luma = clamp(0.2125 * R + 0.7154 * G + 0.0721 * B, 0.0, 1.0)`, `w_dist = clamp(1.0 - d_in / max(bleed_dist_pt, 1e-4), 0.0, 1.0)`, `darken = if darken_blend { 1.0 - luma } else { 1.0 }`, and returns `((darken * darken * w_dist)^2 * bleed_opacity).clamp(0.0, 1.0)`.
4. **Canonical 2D 60 Hz Second-Order Viscous Spring Integrator (`ViscousSpringState2d`, `REQ-VITREA-08.4`):**
   - `pub struct ViscousSpringState2d { pub position_pt: [f32; 2], pub velocity_pt_per_sec: [f32; 2] }` in `vitrea::kinematics` (and re-exported at the crate root `vitrea`) provides:
     - `pub const fn new(initial_pt: [f32; 2]) -> Self`
     - `pub fn step_60hz(&mut self, target_pt: [f32; 2], omega: f32, zeta: f32) -> bool` (returns `true` while active, and `false` with `velocity_pt_per_sec = [0.0, 0.0]` and `position_pt = target_pt` once settled within `< 0.05 pt` and `< 0.5 pt/s` for `0 Hz` Reactive Idle GPU sleep)
     - `pub fn jacobian_determinant(&self, r_ref: f32, stretch_gain: f32) -> f32` (verifies area conservation $\det(\mathbf{J}) \equiv 1.0$).

---

## 6. Complete `55 + 5` Tahoe `NSGlassEffectView` / `QuartzCore` (`qc_mod_3.ll`) 5-Sublayer & G2 `supercircle_sdf` Pipeline (`REQ-VITREA-09`)

1. **Exact G2 Continuous-Curvature `supercircle_sdf` (`REQ-VITREA-09.1`):**
   - Disassembled from `_ZN2CA3OGL5Metal12ShaderUtils_IfE15supercircle_sdfEDv2_fS4_fS4_` (`qc_mod_3.ll` lines 956–1043):
   - `pub fn sdf_supercircle_sample(pt: Vec2, center: Vec2, half_extents: Vec2, corner_radius: f32) -> SdfSample2d` evaluates Apple's 4th-degree rational G2 squircle polynomial with corner extension `1.5286648 * r`, coefficients `[-0.926054, 3.1560097, -3.64122, 1.2680296, 0.268531]`, and circular-capsule interpolation (`%10 = @air.mix.f32(1.5286648 * r, r, is_circular)` and `%57 = @air.mix.f32(d_sc, d_circ, is_circular)`) so full stadium capsules (`corner_radius == min(half_extents.x, half_extents.y)`) remain circular while rectangular cards use G2 supercircle corners.
2. **Exact 4th-Degree `erf` Gaussian Shadow Mask (`REQ-VITREA-09.2`):**
   - Disassembled from `glass_background_base` (`qc_mod_3.ll` lines 99–116):
   - `pub fn gaussian_erf_shadow_mask(d_shadow: f32, inv_radius: f32) -> f32` evaluates $u = 4.0 \cdot \text{clamp}(0.25 \cdot d_{\text{shadow}} \cdot \text{inv\_radius} + 0.5,\, 0.0,\, 1.0) - 2.0$ and returns $\text{clamp}(0.5 + u \cdot (-0.56054688 + u^2 \cdot (0.16821289 + u^2 \cdot (-0.03326416 + 0.00295448 \cdot u^2))),\, 0.0,\, 1.0)$.
3. **Complete 5-Sublayer Compositing Functions (`REQ-VITREA-09.3`):**
   - **Sublayer 1 (`CAPortalLayer` + `vibrantColorMatrix`)**: `pub fn apply_sublayer1_vibrant_color_matrix(rgb: [f32; 3]) -> [f32; 3]` (`[0.80866, -0.64375, -0.06491; -0.19133, 0.35632, -0.06499; -0.19139, -0.64363, 0.93502]`).
   - **Sublayer 2 (`CABackdropLayer` + `CAFilter("glassBackground")`)**: combines `quarter_circle_refraction_disp` (inner & outer blended across `refraction_dist0..1` by `refraction_opacity`), piecewise `evaluate_piecewise_blur_opacity(d_eff: f32, blur_opacities: [f32; 4], blur_distances: [f32; 4]) -> f32`, `ycc_composite_color_matrix` (`face_cm`, `bleed_cm`, `shadow_cm`), `luminance_damped_edge_bleed_weight`, and `gaussian_erf_shadow_mask` at `pt + shadow_offset`.
   - **Sublayer 3 (`CASDFLayer` + `CASDFFillEffect` + `screenBlendMode`)**: `pub fn apply_sublayer3_screen_fill(rgb: [f32; 3], fill_rgb: [f32; 3], fill_alpha: f32, opacity: f32) -> [f32; 3]` (`1.0 - (1.0 - rgb) * (1.0 - fill_rgb * (fill_alpha * opacity))`).
   - **Sublayer 4 (`CASDFLayer` + `CASDFKeyFillHighlightEffect` 1px Anti-Aliased Rim) & Sublayer 5 (`CASDFLayer` + `CASDFGlassHighlightEffect` + `plusL`)**: `pub fn evaluate_sublayer4_5_rim_highlights(d_in: f32, normal: Vec2, key_fill_opacity: f32, glass_hl_opacity: f32, glass_hl_angle_rad: f32, glass_hl_height_pt: f32, blur_luma: f32) -> f32` evaluates Apple's exact `sdf_key_fill_highlight` (`qc_mod_0.ll` lines 6783–6902) with `keyHeight = 1.0`, `fillHeight = 1.0`, `keyAngle = -pi/4`, `fillAngle = +3*pi/4`, `keyAmount = 0.5`, `fillAmount = 0.5`, `curvature = 0.7`, and 1-pixel anti-aliased inner window `saturate(d_in + 0.5) * saturate(1.5 - d_in)`.
4. **Gradient-Dot-Product Weighted `sdf_union` (`qc_mod_0.ll` lines 5697–5733, `REQ-VITREA-09.4`):**
   - Disassembled from `_ZN2CA3OGL5Metal12ShaderUtils_IDhE9sdf_unionEDv4_DhS4_Dh` (`qc_mod_0.ll` lines 5705–5709):
   - `pub fn sdf_smooth_union_with_grad(a: SdfSample2d, b: SdfSample2d, merge_k: f32) -> SdfSample2d` scales `merge_k` by the gradient opposition factor `k_eff = (0.5 - 0.5 * a.gradient.dot(b.gradient)).clamp(0.0, 1.0) * merge_k` so opposing capsule end-caps (`dot = -1.0`) merge with full `k_eff = merge_k` while co-oriented parallel edges (`dot = +1.0`) have `k_eff = 0.0` (zero artificial bulge along aligned top/bottom edges).
