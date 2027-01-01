//! Sampler and MSAA inputs that adaptive greedy meshing reads from [`Renderer`] (#29828).

use super::Renderer;

/// Fallback sprite width (vanilla 16×16) if `sprite_textures` is empty.
const DEFAULT_SPRITE_TEXELS: u16 = 16;
/// Maximum sprite width exposed to the greedy policy (`SectionView::texel_log2` clamps to 12).
const MAX_SPRITE_TEXELS: u32 = 4096;

impl Renderer {
    /// What adaptive greedy meshing reads of the renderer's active filtering and MSAA state:
    /// `(texture_filtering, max_anisotropy, sprite_texels, msaa)`.
    pub fn greedy_render_inputs(&self) -> (u8, u8, u16, bool) {
        let filtering = self.texture_filtering.min(2) as u8;
        let max_aniso = self.max_anisotropy.min(16) as u8;
        let sprite_texels = self
            .sprite_textures
            .first()
            .map_or(DEFAULT_SPRITE_TEXELS, |t| {
                t.width().clamp(1, MAX_SPRITE_TEXELS) as u16
            });
        let msaa = self.msaa_samples() > 1;
        (filtering, max_aniso, sprite_texels, msaa)
    }

    /// The renderer's effective TAA upscaling ratio (`1.0` when TAA is disabled, held at native
    /// resolution for a native pack, or failed to initialise its pipeline).
    pub fn greedy_upscale_ratio(&self) -> f32 {
        if !self.world_post.supports_taa() {
            return 1.0;
        }
        let ratio = self.world_post.taa_upscale();
        if ratio.is_finite() {
            ratio.clamp(1.0, 4.0)
        } else {
            1.0
        }
    }
}
