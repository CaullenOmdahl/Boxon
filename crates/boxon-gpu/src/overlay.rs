//! D3D12 3-tier quality overlay: `F10` / `View+Menu` toggle, keyboard/gamepad
//! navigation helpers, bitmap font rasterization, and swapchain backbuffer
//! alpha compositing onto the host swapchain.

use boxon_core::live_config::D3d12OverlaySnapshot;

const WM_KEYDOWN: u32 = 0x0100;
const WM_SYSKEYDOWN: u32 = 0x0104;
const VK_F10: usize = 0x79;
const VK_TAB: usize = 0x09;
const VK_RETURN: usize = 0x0D;
const VK_ESCAPE: usize = 0x1B;
const VK_LEFT: usize = 0x25;
const VK_UP: usize = 0x26;
const VK_RIGHT: usize = 0x27;
const VK_DOWN: usize = 0x28;

pub(crate) const PANEL_WIDTH: u32 = 460;
pub(crate) const PANEL_HEIGHT: u32 = 152;
const SCALE: u32 = 2;

/// Returns `true` on the initial key-down transition for `VK_F10`.
pub(crate) fn is_overlay_hotkey(message: u32, wparam: usize, lparam: isize) -> bool {
    let was_down = (lparam & (1 << 30)) != 0;
    !was_down && matches!(message, WM_KEYDOWN | WM_SYSKEYDOWN) && wparam == VK_F10
}

/// Maps key presses while the D3D12 overlay is open to `boxon_core::live_config::overlay_d3d12_nav` actions.
pub(crate) fn overlay_nav_for_key(message: u32, wparam: usize, lparam: isize) -> Option<u64> {
    let was_down = (lparam & (1 << 30)) != 0;
    if was_down || message != WM_KEYDOWN {
        return None;
    }
    match wparam {
        VK_UP => Some(2),
        VK_DOWN => Some(3),
        VK_LEFT => Some(4),
        VK_RIGHT => Some(5),
        VK_RETURN => Some(6),
        VK_ESCAPE => Some(7),
        VK_TAB => Some(9),
        _ => None,
    }
}

/// Premultiplied RGBA8 bitmap surface for the D3D12 overlay card.
pub(crate) struct OverlaySurface {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) rgba: Vec<u8>,
}

const FONT: [[u8; 7]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' '
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04], // '!'
    [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A], // '#'
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04], // '$'
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03], // '%'
    [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D], // '&'
    [0x06, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00], // '\''
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // '('
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // ')'
    [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00], // '*'
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x08], // ','
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C], // '.'
    [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10], // '/'
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // '0'
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // '1'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F], // '2'
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E], // '3'
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // '4'
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // '5'
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // '6'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // '7'
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // '8'
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // '9'
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00], // ':'
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08], // ';'
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // '<'
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // '='
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // '>'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04], // '?'
    [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E], // '@'
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'A'
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // 'B'
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // 'C'
    [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E], // 'D'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // 'E'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // 'F'
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F], // 'G'
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'H'
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'I'
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C], // 'J'
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // 'K'
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // 'L'
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // 'M'
    [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11], // 'N'
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'O'
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // 'P'
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // 'Q'
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // 'R'
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E], // 'S'
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // 'T'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'U'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'V'
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11], // 'W'
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // 'X'
    [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04], // 'Y'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // 'Z'
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // '['
    [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01], // '\\'
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // ']'
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // '_'
    [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // 'a'
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E], // 'b'
    [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E], // 'c'
    [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F], // 'd'
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // 'e'
    [0x06, 0x08, 0x08, 0x1E, 0x08, 0x08, 0x08], // 'f'
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E], // 'g'
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11], // 'h'
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // 'i'
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // 'j'
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // 'k'
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'l'
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11], // 'm'
    [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11], // 'n'
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // 'o'
    [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10], // 'p'
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01], // 'q'
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // 'r'
    [0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E], // 's'
    [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06], // 't'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D], // 'u'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'v'
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A], // 'w'
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // 'x'
    [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'y'
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // 'z'
    [0x06, 0x08, 0x08, 0x10, 0x08, 0x08, 0x06], // '{'
    [0x04, 0x04, 0x04, 0x00, 0x04, 0x04, 0x04], // '|'
    [0x0C, 0x02, 0x02, 0x01, 0x02, 0x02, 0x0C], // '}'
    [0x08, 0x15, 0x02, 0x00, 0x00, 0x00, 0x00], // '~'
];

#[inline]
fn fill_rect(buf: &mut [u8], w: u32, h: u32, x: u32, y: u32, rw: u32, rh: u32, rgba: [u8; 4]) {
    let x1 = x.saturating_add(rw).min(w);
    let y1 = y.saturating_add(rh).min(h);
    for py in y..y1 {
        let row = (py * w * 4) as usize;
        for px in x..x1 {
            let idx = row + (px as usize) * 4;
            buf[idx..idx + 4].copy_from_slice(&rgba);
        }
    }
}

fn draw_text(buf: &mut [u8], w: u32, h: u32, mut x: u32, y: u32, s: &str, rgba: [u8; 4]) {
    for ch in s.chars() {
        let u = ch as u32;
        if (0x20..=0x7E).contains(&u) {
            let glyph = &FONT[(u - 0x20) as usize];
            for (row_idx, &bits) in glyph.iter().enumerate() {
                for col in 0..5u32 {
                    if bits & (1 << (4 - col)) != 0 {
                        fill_rect(
                            buf,
                            w,
                            h,
                            x + col * SCALE,
                            y + (row_idx as u32) * SCALE,
                            SCALE,
                            SCALE,
                            rgba,
                        );
                    }
                }
            }
        }
        x += 6 * SCALE;
    }
}

/// Rasterizes the current D3D12 overlay state into an RGBA8 bitmap card.
pub(crate) fn rasterize(snap: D3d12OverlaySnapshot) -> OverlaySurface {
    let (w, h) = (PANEL_WIDTH, PANEL_HEIGHT);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    let bg = [18, 22, 30, 232];
    let border = [96, 165, 250, 255];
    let highlight = [46, 84, 148, 240];
    let header_fg = [147, 197, 253, 255];
    let normal_fg = [232, 236, 242, 255];
    let selected_fg = [255, 244, 180, 255];

    fill_rect(&mut rgba, w, h, 0, 0, w, h, bg);
    fill_rect(&mut rgba, w, h, 0, 0, w, 2, border);
    fill_rect(&mut rgba, w, h, 0, h - 2, w, 2, border);
    fill_rect(&mut rgba, w, h, 0, 0, 2, h, border);
    fill_rect(&mut rgba, w, h, w - 2, 0, 2, h, border);

    draw_text(&mut rgba, w, h, 14, 12, "BOXON OVERLAY  [F10 / ESC]", header_fg);

    let scale_pct = (snap.render_scale * 100.0).round() as u32;
    let fps_text = if snap.fps_limit == 0 {
        "Uncapped".to_owned()
    } else {
        format!("{} fps", snap.fps_limit)
    };
    let mode_text = if snap.borderless {
        "Borderless"
    } else {
        "Windowed"
    };
    let console_text = if snap.console_series_s {
        "Series S"
    } else {
        "Series X"
    };
    let rows = [
        format!("Render Scale    {:>3}%", scale_pct),
        format!("FPS Limit       {}", fps_text),
        format!("Display Mode    {}", mode_text),
        format!("Console         {}", console_text),
    ];
    let active = snap.cursor % rows.len();
    for (i, line) in rows.iter().enumerate() {
        let y = 40 + (i as u32) * 24;
        if i == active {
            fill_rect(&mut rgba, w, h, 8, y - 3, w - 16, 20, highlight);
            draw_text(&mut rgba, w, h, 14, y, &format!("> {line}"), selected_fg);
        } else {
            draw_text(&mut rgba, w, h, 14, y, &format!("  {line}"), normal_fg);
        }
    }

    OverlaySurface {
        width: w,
        height: h,
        rgba,
    }
}

#[cfg(windows)]
mod gpu {
    use std::sync::Mutex;

    use boxon_core::live_config::D3d12OverlaySnapshot;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::{PCSTR, s};

    use super::{PANEL_HEIGHT, PANEL_WIDTH, rasterize};
    use crate::host::{Host, HostList, transition};

    const OVERLAY_SHADER: &str = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=1), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
Texture2D<float4> card : register(t0);
SamplerState samp : register(s0);
struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.pos = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
[RootSignature(RS)]
float4 ps(V v) : SV_Target {
    return card.SampleLevel(samp, v.uv, 0);
}
"#;

    struct Pipeline {
        format: DXGI_FORMAT,
        root: ID3D12RootSignature,
        pso: ID3D12PipelineState,
        views: ID3D12DescriptorHeap,
        tex: ID3D12Resource,
        last_snap: Option<D3d12OverlaySnapshot>,
    }

    // SAFETY: D3D12 resources and pipelines are free-threaded.
    unsafe impl Send for Pipeline {}

    fn compile(entry: PCSTR, target: PCSTR) -> windows::core::Result<ID3DBlob> {
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: shader source and static names outlive the D3DCompile call.
        unsafe {
            D3DCompile(
                OVERLAY_SHADER.as_ptr().cast(),
                OVERLAY_SHADER.len(),
                s!("overlay"),
                None,
                None,
                entry,
                target,
                0,
                0,
                &mut code,
                None,
            )?;
        }
        code.ok_or_else(windows::core::Error::empty)
    }

    fn make_pipeline(host: &Host, format: DXGI_FORMAT) -> windows::core::Result<Pipeline> {
        let (vs, ps) = (compile(s!("vs"), s!("vs_5_1"))?, compile(s!("ps"), s!("ps_5_1"))?);
        // SAFETY: D3D12 device and compiled bytecode blobs stay valid during pipeline setup.
        unsafe {
            let bytes = |b: &ID3DBlob| {
                std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
            };
            let device = &host.device;
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes(&vs))?;
            let code = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
                pShaderBytecode: b.GetBufferPointer(),
                BytecodeLength: b.GetBufferSize(),
            };
            let mut blend = D3D12_BLEND_DESC::default();
            blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                SrcBlend: D3D12_BLEND_SRC_ALPHA,
                DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOp: D3D12_BLEND_OP_ADD,
                SrcBlendAlpha: D3D12_BLEND_ONE,
                DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOpAlpha: D3D12_BLEND_OP_ADD,
                RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                ..Default::default()
            };
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs),
                PS: code(&ps),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            let pso = device.CreateGraphicsPipelineState(&desc)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(PANEL_WIDTH),
                Height: PANEL_HEIGHT,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                None,
                &mut tex,
            )?;
            let tex = tex.ok_or_else(windows::core::Error::empty)?;
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            };
            device.CreateShaderResourceView(
                &tex,
                Some(&srv),
                views.GetCPUDescriptorHandleForHeapStart(),
            );
            Ok(Pipeline {
                format,
                root,
                pso,
                views,
                tex,
                last_snap: None,
            })
        }
    }

    pub(crate) fn draw_onto(
        host: &Host,
        copy: &HostList,
        back: &ID3D12Resource,
        target_w: u32,
        target_h: u32,
        format: DXGI_FORMAT,
    ) {
        static STATE: Mutex<Option<Pipeline>> = Mutex::new(None);
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|p| p.format != format) {
            match make_pipeline(host, format) {
                Ok(p) => *guard = Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "D3D12 quality overlay setup failed");
                    return;
                }
            }
        }
        let Some(p) = guard.as_mut() else { return };
        let snap = boxon_core::live_config::overlay_d3d12_snapshot();
        let list = &copy.list;

        if p.last_snap != Some(snap) {
            let surface = rasterize(snap);
            let row_pitch = (surface.width * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let total_bytes = u64::from(row_pitch) * u64::from(surface.height);
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            };
            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total_bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut upload: Option<ID3D12Resource> = None;
            // SAFETY: upload buffer spans `total_bytes`; mapped CPU pointer is written row-by-row then unmapped.
            unsafe {
                if host
                    .device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &buf_desc,
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        None,
                        &mut upload,
                    )
                    .is_err()
                {
                    return;
                }
                let Some(upload) = upload else { return };
                let mut ptr = std::ptr::null_mut();
                if upload.Map(0, None, Some(&mut ptr)).is_err() || ptr.is_null() {
                    return;
                }
                let dst = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), total_bytes as usize);
                let src_pitch = (surface.width * 4) as usize;
                for y in 0..surface.height as usize {
                    let s0 = y * src_pitch;
                    let d0 = y * (row_pitch as usize);
                    dst[d0..d0 + src_pitch].copy_from_slice(&surface.rgba[s0..s0 + src_pitch]);
                }
                upload.Unmap(0, None);

                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: surface.width,
                                Height: surface.height,
                                Depth: 1,
                                RowPitch: row_pitch,
                            },
                        },
                    },
                };
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&p.tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                };
                list.ResourceBarrier(&[transition(
                    &p.tex,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                list.ResourceBarrier(&[transition(
                    &p.tex,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
                copy.keep(&upload);
            }
            p.last_snap = Some(snap);
        }

        let panel_w = PANEL_WIDTH.min(target_w.saturating_sub(24)).max(1);
        let panel_h = PANEL_HEIGHT.min(target_h.saturating_sub(24)).max(1);
        // SAFETY: `back` is in `D3D12_RESOURCE_STATE_RENDER_TARGET`, `p.tex` is `PIXEL_SHADER_RESOURCE`,
        // and `copy` retains resources until GPU completion.
        unsafe {
            let rtv = host.rtv(back, None);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.SetDescriptorHeaps(&[Some(p.views.clone())]);
            list.SetGraphicsRootSignature(&p.root);
            list.SetPipelineState(&p.pso);
            list.SetGraphicsRootDescriptorTable(0, p.views.GetGPUDescriptorHandleForHeapStart());
            list.IASetPrimitiveTopology(
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            );
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 24.0,
                TopLeftY: 24.0,
                Width: panel_w as f32,
                Height: panel_h as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                left: 24,
                top: 24,
                right: 24 + panel_w as i32,
                bottom: 24 + panel_h as i32,
            }]);
            list.DrawInstanced(3, 1, 0, 0);
        }
    }
}

#[cfg(windows)]
pub(crate) use gpu::draw_onto;

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use boxon_core::live_config::{
        is_overlay_open, overlay_d3d12_nav, overlay_d3d12_snapshot, reset_d3d12_overlay_for_test,
    };

    use super::*;

    static OVERLAY_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn overlay_f10_hotkey_toggles_and_nav_updates_d3d12_snapshot() {
        let _guard = OVERLAY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_d3d12_overlay_for_test();

        assert!(is_overlay_hotkey(WM_KEYDOWN, VK_F10, 0));
        assert!(is_overlay_hotkey(WM_SYSKEYDOWN, VK_F10, 0));
        assert!(!is_overlay_hotkey(WM_KEYDOWN, VK_F10, 1 << 30));
        assert!(!is_overlay_hotkey(WM_KEYDOWN, VK_RETURN, 0));

        assert!(overlay_d3d12_nav(1));
        assert!(is_overlay_open());

        let down = overlay_nav_for_key(WM_KEYDOWN, VK_DOWN, 0).expect("NAV_DOWN");
        assert!(overlay_d3d12_nav(down));
        let row1 = overlay_d3d12_snapshot();

        let up = overlay_nav_for_key(WM_KEYDOWN, VK_UP, 0).expect("NAV_UP");
        assert!(overlay_d3d12_nav(up));
        assert_ne!(overlay_d3d12_snapshot().cursor, row1.cursor);

        let right = overlay_nav_for_key(WM_KEYDOWN, VK_RIGHT, 0).expect("NAV_RIGHT");
        let before_scale = overlay_d3d12_snapshot().render_scale;
        assert!(overlay_d3d12_nav(right));
        assert_ne!(overlay_d3d12_snapshot().render_scale, before_scale);

        let back = overlay_nav_for_key(WM_KEYDOWN, VK_ESCAPE, 0).expect("NAV_BACK");
        assert!(!overlay_d3d12_nav(back));
        assert!(!is_overlay_open());
    }

    #[test]
    fn overlay_rasterize_renders_distinct_pixels_for_cursor_and_settings() {
        let s0 = D3d12OverlaySnapshot {
            render_scale: 0.75,
            fps_limit: 60,
            borderless: false,
            console_series_s: false,
            cursor: 0,
        };
        let s1 = D3d12OverlaySnapshot {
            cursor: 2,
            borderless: true,
            ..s0
        };
        let surf0 = rasterize(s0);
        let surf1 = rasterize(s1);
        assert_eq!(surf0.width, PANEL_WIDTH);
        assert_eq!(surf0.height, PANEL_HEIGHT);
        assert_eq!(surf0.rgba.len(), (PANEL_WIDTH * PANEL_HEIGHT * 4) as usize);
        assert_ne!(surf0.rgba, surf1.rgba);
    }
}
