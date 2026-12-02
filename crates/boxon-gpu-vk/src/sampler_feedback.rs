//! D3D12 Sampler Feedback resources (`DXGI_FORMAT_SAMPLER_FEEDBACK_*`) and
//! software resolve / encode helpers (`D3D12_RESOLVE_MODE_DECODE/ENCODE_SAMPLER_FEEDBACK`).

pub const DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE: u32 = 189;
pub const DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE: u32 = 190;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedbackKind {
    MinMipOpaque,
    MipRegionUsedOpaque,
}

impl FeedbackKind {
    pub fn from_format(format: u32) -> Option<Self> {
        match format {
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE => Some(Self::MinMipOpaque),
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE => Some(Self::MipRegionUsedOpaque),
            _ => None,
        }
    }
}

/// Paired mip region dimensions (`D3D12_MIP_REGION`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MipRegion {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

impl MipRegion {
    /// Validates a D3D12 sampler feedback mip region: power-of-two texel tile sizes
    /// (`width`, `height` in `4..=1024`, `depth` in `1..=16`).
    pub fn validate(self) -> Result<Self, &'static str> {
        let valid_2d = |v: u32| v.is_power_of_two() && (4..=1024).contains(&v);
        if !valid_2d(self.width) || !valid_2d(self.height) {
            return Err("sampler feedback mip region width/height must be power of two in 4..=1024");
        }
        if !self.depth.is_power_of_two() || !(1..=16).contains(&self.depth) {
            return Err("sampler feedback mip region depth must be power of two in 1..=16");
        }
        Ok(self)
    }

    pub fn from_raw(raw: [u32; 3]) -> Result<Self, &'static str> {
        Self {
            width: raw[0],
            height: raw[1],
            depth: raw[2],
        }
        .validate()
    }
}

/// True when a `ResourceDesc1` describes a D3D12 Sampler Feedback texture rather than
/// a console 189/190 color format (`mip_region` must be non-zero).
pub fn is_feedback_desc(format: u32, mip_region: [u32; 3]) -> bool {
    FeedbackKind::from_format(format).is_some() && mip_region != [0, 0, 0]
}

/// Computes `(byte_size, alignment)` (64 KiB aligned) for a `ResourceDesc1` sampler feedback map.
pub fn allocation_size(
    width: u64,
    height: u32,
    depth_or_array: u16,
    mip_region: [u32; 3],
) -> Option<(u64, u64)> {
    const KIB_64: u64 = 64 << 10;
    let region = MipRegion::from_raw(mip_region).ok()?;
    if width == 0 || height == 0 || depth_or_array == 0 {
        return None;
    }
    let grid_w = width.div_ceil(u64::from(region.width));
    let grid_h = u64::from(height).div_ceil(u64::from(region.height));
    let slices = u64::from(depth_or_array).div_ceil(u64::from(region.depth));
    let raw_bytes = grid_w.checked_mul(grid_h)?.checked_mul(slices)?;
    Some((raw_bytes.max(1).checked_next_multiple_of(KIB_64)?, KIB_64))
}

/// Opaque per-region sampler feedback tracker + `R8_UINT` resolve/encode codecs.
#[derive(Clone, Debug)]
pub struct FeedbackMap {
    pub kind: FeedbackKind,
    pub paired_width: u32,
    pub paired_height: u32,
    pub mip_levels: u32,
    pub mip_region: MipRegion,
    pub grid_width: u32,
    pub grid_height: u32,
    /// Minimum observed mip per tile (`0xFF` = unsampled).
    min_mip: Vec<u8>,
    /// Bitmask of touched mip levels per tile (`mip_region_used_opaque`).
    used_mask: Vec<u16>,
}

impl FeedbackMap {
    pub fn new(
        kind: FeedbackKind,
        paired_width: u32,
        paired_height: u32,
        mip_levels: u32,
        mip_region: MipRegion,
    ) -> Result<Self, &'static str> {
        let mip_region = mip_region.validate()?;
        if paired_width == 0 || paired_height == 0 || mip_levels == 0 || mip_levels > 16 {
            return Err("invalid paired texture dimensions or mip count");
        }
        let grid_width = paired_width.div_ceil(mip_region.width);
        let grid_height = paired_height.div_ceil(mip_region.height);
        let cells = usize::try_from(grid_width)
            .ok()
            .and_then(|w| w.checked_mul(grid_height as usize))
            .ok_or("feedback tile grid overflow")?;
        Ok(Self {
            kind,
            paired_width,
            paired_height,
            mip_levels,
            mip_region,
            grid_width,
            grid_height,
            min_mip: vec![0xFF; cells],
            used_mask: vec![0; cells],
        })
    }

    /// Number of tiles in the decoded `R8_UINT` surface (`grid_width * grid_height`).
    pub fn tile_count(&self) -> usize {
        self.min_mip.len()
    }

    /// Records a shader sample of paired texture texel `(x, y)` at `mip`.
    pub fn record_sample_mip(&mut self, x: u32, y: u32, mip: u8) -> Result<(), &'static str> {
        if x >= self.paired_width || y >= self.paired_height || u32::from(mip) >= self.mip_levels {
            return Err("feedback sample coordinates or mip out of bounds");
        }
        let tx = x / self.mip_region.width;
        let ty = y / self.mip_region.height;
        let idx = (ty * self.grid_width + tx) as usize;
        self.min_mip[idx] = self.min_mip[idx].min(mip);
        self.used_mask[idx] |= 1u16 << mip;
        Ok(())
    }

    /// Decodes the opaque feedback map into an `R8_UINT` buffer (`0xFF` = unsampled).
    pub fn resolve_to_r8_uint(&self) -> Vec<u8> {
        match self.kind {
            FeedbackKind::MinMipOpaque => self.min_mip.clone(),
            FeedbackKind::MipRegionUsedOpaque => self
                .used_mask
                .iter()
                .map(|&mask| {
                    if mask == 0 {
                        0xFF
                    } else {
                        mask.trailing_zeros() as u8
                    }
                })
                .collect(),
        }
    }

    /// Encodes a CPU-supplied `R8_UINT` buffer back into the opaque feedback map.
    pub fn encode_from_r8_uint(&mut self, decoded: &[u8]) -> Result<(), &'static str> {
        if decoded.len() != self.tile_count() {
            return Err("decoded R8_UINT length does not match feedback tile count");
        }
        for (i, &val) in decoded.iter().enumerate() {
            if val == 0xFF {
                self.min_mip[i] = 0xFF;
                self.used_mask[i] = 0;
            } else if u32::from(val) < self.mip_levels {
                self.min_mip[i] = val;
                self.used_mask[i] = 1u16 << val;
            } else {
                return Err("encoded mip value exceeds paired resource mip count");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_feedback_min_mip_decode_and_encode_roundtrip() {
        let region = MipRegion {
            width: 16,
            height: 16,
            depth: 1,
        };
        let mut map = FeedbackMap::new(FeedbackKind::MinMipOpaque, 64, 32, 6, region).unwrap();
        assert_eq!((map.grid_width, map.grid_height), (4, 2));
        assert_eq!(map.tile_count(), 8);

        map.record_sample_mip(18, 4, 3).unwrap();
        map.record_sample_mip(20, 8, 1).unwrap();
        map.record_sample_mip(50, 20, 4).unwrap();

        let decoded = map.resolve_to_r8_uint();
        assert_eq!(decoded, vec![0xFF, 1, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 4]);

        let mut encoded = FeedbackMap::new(FeedbackKind::MinMipOpaque, 64, 32, 6, region).unwrap();
        encoded.encode_from_r8_uint(&decoded).unwrap();
        assert_eq!(encoded.resolve_to_r8_uint(), decoded);

        let mut used =
            FeedbackMap::new(FeedbackKind::MipRegionUsedOpaque, 64, 32, 6, region).unwrap();
        used.record_sample_mip(0, 0, 2).unwrap();
        used.record_sample_mip(1, 1, 4).unwrap();
        assert_eq!(used.resolve_to_r8_uint()[0], 2);
        assert_eq!(used.resolve_to_r8_uint()[1], 0xFF);
    }

    #[test]
    fn sampler_feedback_mip_region_validation_and_allocation_size() {
        assert!(
            MipRegion {
                width: 12,
                height: 16,
                depth: 1
            }
            .validate()
            .is_err()
        );
        assert!(
            MipRegion {
                width: 2,
                height: 16,
                depth: 1
            }
            .validate()
            .is_err()
        );
        assert!(
            MipRegion {
                width: 16,
                height: 16,
                depth: 32
            }
            .validate()
            .is_err()
        );
        assert!(!is_feedback_desc(189, [0, 0, 0]));
        assert!(is_feedback_desc(
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE,
            [16, 16, 1]
        ));
        let (size, align) = allocation_size(4096, 2048, 1, [16, 16, 1]).unwrap();
        assert_eq!(align, 64 << 10);
        assert_eq!(size, 64 << 10);
    }
}
