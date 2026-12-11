//! Sharpening of the upscaled picture, one strength for whichever upscaler
//! answers the title's (the layer's settings, [`ask`]): FSR sharpens with
//! its own RCAS, given the strength in its dispatch (`crate::fsr`); DLSS
//! has no sharpening of its own, so an NIS (sharpen-only) or RCAS pass runs
//! on DLSS's output in the title's command list. With the title's own upscaler nothing is sharpened.
//!
//! The title sharpens neither: its FidelityFX dispatch asks for none (the
//! FSR object's sharpness, 0 from its constructor), and its own sharpening
//! pass runs only below upscaler mode 2, so never with TAA2 (6) or
//! FidelityFX (7). Off
//! by default, as on the console.
//!
//! # The pass ([`prepare`] + [`record_prepared`])
//!
//! NVIDIA's sources (Image Scaling SDK 1.0.3, MIT: `nis/LICENSE.txt`),
//! unchanged, `NVSharpen` with the options NVIDIA's `NISOptimizer` gives
//! sharpening alone on its own cards (DLSS runs on no other), compiled by
//! `D3DCompile` at the first pass (`crate::host::compile`, cs_5_1; NIS's
//! HLSL 5 path takes both compilers it may be, Microsoft's and Wine's
//! vkd3d-shader). NIS reads one texture and writes another; DLSS wrote the
//! title's output, so the output's first subresource is copied into a
//! texture of ours (made for its size and format, again when they change)
//! and NIS writes from that back into the output. The output stands in the
//! unordered access layout the title hands it in (`crate::dlss` `output`):
//! it is taken to the copy's layout and back around the copy, and NIS
//! writes it there. Our texture rests in the common layout, which holds
//! the shader's read, and is taken to the copy's layout and back around
//! the copy; those barriers order the copy after the previous pass's read
//! and before this one's. Root
//! signature, pipeline and the shader-visible heap of the two views are
//! ours; the title's next draw or dispatch sets its own again
//! (`crate::draw::State::after_foreign`, as after NGX).
//! With #5499 enabled and a matching output, DLSS writes directly into our
//! UAV scratch instead. Only the scratch transitions UAV -> SRV -> UAV.
//!
//! The mode follows the context's FFX_HDR. With it the upscaler's output
//! is linear and scene-referred (the title's tone mapping comes after it):
//! NIS's linear HDR mode, which sharpens the square root of the luminance
//! and scales the colour by the change, never below 0, and with no clamp
//! (its clamp, at 12.5, would cut the highlights the tone mapping has yet
//! to compress). Without it the input is in [0, 1], as FSR takes it: the
//! SDR mode, which adds the change to each channel, clamped to [0, 1].
//! Not known: where the title's unexposed values lie against the scale
//! NIS's linear mode is tuned for (1.0 is 80 nits, 12.5 is 1000); its edge
//! threshold and its luminance ramp are absolute, its correction relative.
//!
//! A failure (the compiler, the host's objects, a format the host cannot
//! sample or store) is said once and gives the pass up for the run: the
//! picture stays as DLSS made it.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{AcqRel, Relaxed, Release}};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS};
use crate::host::HostList;

/// The strength asked for, 0 (off) to 1, as an `f32`'s bits.
static ASKED: AtomicU32 = AtomicU32::new(0);
static SHARPENER: SharpenerSelection = SharpenerSelection::new();

/// Selects RCAS instead of NIS for subsequent DLSS evaluations.
pub fn ask_rcas(rcas: bool) {
    SHARPENER.set_rcas(rcas);
}


/// Asks for a strength, 0 (off) to 1; taken at the next dispatch.
pub fn ask(strength: f64) {
    let s = if strength.is_finite() { strength.clamp(0.0, 1.0) as f32 } else { 0.0 };
    ASKED.store(s.to_bits(), Relaxed);
}

/// The strength asked for, 0 (off) to 1.
pub fn strength() -> f32 {
    f32::from_bits(ASKED.load(Relaxed))
}

const RCAS: &str = include_str!("rcas.hlsl");
const RCAS_BLOCK: u32 = 8;

const NIS_MAIN: &str = include_str!("nis/NIS_Main.hlsl");
const NIS_SCALER: &str = include_str!("nis/NIS_Scaler.h");

/// `NISOptimizer` (`NIS_Config.h`) for sharpening alone on NVIDIA's cards:
/// 32 by 32 pixels to a group of 128 threads.
const BLOCK: u32 = 32;
const THREADS: u32 = 128;

/// Views in our heap, used as a ring: a pass writes two (our texture's
/// shader view, the output's unordered access view), which last until its
/// list has run.
const VIEWS: u32 = 64;

/// The first subresource, as a barrier's range.
const FIRST: [u32; 6] = [0; 6];

/// Why the pass was given up for the run.
static GIVEN_UP: OnceLock<String> = OnceLock::new();
static FAILED_PIPE: [OnceLock<String>; 4] = [const { OnceLock::new() }; 4];
/// The frame of the last DLSS evaluation ([`record`]; 0: none yet) and
/// whether it was HDR.
static LAST_DLSS: AtomicU64 = AtomicU64::new(0);
static HDR: AtomicBool = AtomicBool::new(false);
/// Passes recorded since the last report; copies of the output made since
/// the start.
static PASSES: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("sharpening: post-DLSS pass given up for the run; DLSS's picture is not sharpened: {why}");
    }
}

/// `NISConfig` (`NIS_Config.h`), the shader's constants in their order
/// (read by the shader alone, from the bytes).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Config {
    detect_ratio: f32,
    detect_thres: f32,
    min_contrast_ratio: f32,
    ratio_norm: f32,
    contrast_boost: f32,
    eps: f32,
    sharp_start_y: f32,
    sharp_scale_y: f32,
    sharp_strength_min: f32,
    sharp_strength_scale: f32,
    sharp_limit_min: f32,
    sharp_limit_scale: f32,
    scale: [f32; 2],
    dst_norm: [f32; 2],
    src_norm: [f32; 2],
    input_viewport: [u32; 4],
    output_viewport: [u32; 4],
    reserved: [f32; 2],
}

/// The constants' 32-bit values.
const CONSTANTS: u32 = (size_of::<Config>() / 4) as u32;
const _: () = assert!(CONSTANTS == 28);

/// `NVSharpenUpdateConfig` (`NIS_Config.h`) for the whole of a `width` x
/// `height` texture, sharpness `sharpness`, linear HDR (`hdr`) or SDR.
fn config(sharpness: f32, width: u32, height: u32, hdr: bool) -> Config {
    let slider = sharpness.clamp(0.0, 1.0) - 0.5;
    // Different scales below and above the middle: 0 sharpens nothing, 1
    // not too much.
    let (max_scale, min_scale, limit_scale) = if slider >= 0.0 { (1.25, 1.25, 1.25) } else { (1.75, 1.0, 1.0) };
    let (detect_thres, min_contrast, max_contrast, start_y, end_y) =
        if hdr { (32.0 / 1024.0, 1.5, 5.0, 0.3, 0.5) } else { (64.0 / 1024.0, 2.0, 10.0, 0.45, 0.9) };
    let (strength_min, strength_max, limit_min, limit_max) = if hdr {
        (
            (0.4 + slider * min_scale * 1.1f32).max(0.0),
            2.2 + slider * max_scale * 1.8,
            (0.10 + slider * limit_scale * 0.28f32).max(0.06),
            0.6 + slider * limit_scale * 0.6,
        )
    } else {
        (
            (0.4 + slider * min_scale * 1.2f32).max(0.0),
            1.6 + slider * max_scale * 1.8,
            (0.14 + slider * limit_scale * 0.32f32).max(0.1),
            0.5 + slider * limit_scale * 0.6,
        )
    };
    let norm = [1.0 / width as f32, 1.0 / height as f32];
    Config {
        detect_ratio: 2.0 * 1127.0 / 1024.0,
        detect_thres,
        min_contrast_ratio: min_contrast,
        ratio_norm: 1.0 / (max_contrast - min_contrast),
        contrast_boost: 1.0,
        eps: 1.0 / 255.0,
        sharp_start_y: start_y,
        sharp_scale_y: 1.0 / (end_y - start_y),
        sharp_strength_min: strength_min,
        sharp_strength_scale: strength_max - strength_min,
        sharp_limit_min: limit_min,
        sharp_limit_scale: limit_max - limit_min,
        scale: [1.0, 1.0],
        dst_norm: norm,
        src_norm: norm,
        input_viewport: [0, 0, width, height],
        output_viewport: [0, 0, width, height],
        reserved: [0.0; 2],
    }
}

/// The shader's source: NIS's options ahead of its main file, its header
/// in the place the main file includes it.
fn source(hdr: bool) -> String {
    let options = format!(
        "#define NIS_SCALER 0\n#define NIS_HDR_MODE {}\n#define NIS_CLAMP_OUTPUT {}\n#define NIS_BLOCK_WIDTH {BLOCK}\n\
         #define NIS_BLOCK_HEIGHT {BLOCK}\n#define NIS_THREAD_GROUP_SIZE {THREADS}\n",
        u8::from(hdr),
        u8::from(!hdr)
    );
    options + &NIS_MAIN.replacen("#include \"NIS_Scaler.h\"", NIS_SCALER, 1)
}

/// Snapshot the menu choice once per dispatch so the pipeline and its
/// constants cannot come from different algorithms during a live switch.
struct SharpenerSelection(AtomicBool);

impl SharpenerSelection {
    const fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    fn set_rcas(&self, rcas: bool) {
        self.0.store(rcas, Relaxed);
    }

    fn mode(&self, hdr: bool) -> SharpenMode {
        SharpenMode { hdr, rcas: self.0.load(Relaxed) }
    }

    fn dispatch_mode(&self, hdr: bool, strength: f32) -> Option<SharpenMode> {
        (strength > 0.0).then(|| self.mode(hdr))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SharpenMode {
    hdr: bool,
    rcas: bool,
}

impl SharpenMode {
    const fn index(self) -> usize {
        (self.hdr as usize) + 2 * (self.rcas as usize)
    }

    fn pipeline_slot<T>(self, slots: &[OnceLock<T>; 4]) -> &OnceLock<T> {
        &slots[self.index()]
    }

    const fn block(self) -> u32 {
        if self.rcas { RCAS_BLOCK } else { BLOCK }
    }

    const fn name(self) -> &'static str {
        if self.rcas { "RCAS" } else { "NIS" }
    }

    fn constants(self, strength: f32, width: u32, height: u32) -> DispatchConstants {
        if self.rcas {
            DispatchConstants::Rcas([strength.to_bits(), width, height, 0])
        } else {
            DispatchConstants::Nis(config(strength, width, height, self.hdr))
        }
    }
}

enum DispatchConstants {
    Rcas([u32; 4]),
    Nis(Config),
}

impl DispatchConstants {
    fn root_values(&self) -> (u32, *const c_void) {
        match self {
            Self::Rcas(values) => (values.len() as u32, values.as_ptr().cast()),
            Self::Nis(values) => (CONSTANTS, (values as *const Config).cast()),
        }
    }
}

/// What the pass records with: the heap of its views, the root signature,
/// pipelines for both algorithms in SDR and linear HDR, and our texture.
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    free_slots: AtomicU32,
    root: ID3D12RootSignature,
    pipelines: [OnceLock<Option<ID3D12PipelineState>>; 4],
    copy: Mutex<Option<ID3D12Resource>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| Pass::new(device).map_err(|e| give_up(format!("its heap or root signature ({e})"))).ok())
        .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        // t0, then u0.
        let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1)];
        let params = [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        // s0: NIS's `samplerLinearClamp`.
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at the live parameters, ranges and
        // sampler; the blob's bytes are used before it is dropped; plain
        // heap creation and queries.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                free_slots: AtomicU32::new(u32::MAX),
                root,
                pipelines: std::array::from_fn(|_| OnceLock::new()),
                copy: Mutex::new(None),
            })
        }
    }

    /// One independent pipeline per algorithm and color mode.
    fn pipeline(&self, device: &ID3D12Device, mode: SharpenMode) -> Option<&ID3D12PipelineState> {
        mode.pipeline_slot(&self.pipelines)
            .get_or_init(|| match self.make(device, mode.hdr, mode.rcas) {
                Ok(pipeline) => Some(pipeline),
                Err(err) => {
                    let name = mode.name();
                    tracing::warn!("sharpening: {name} pipeline failed (HDR {}): {err}", mode.hdr);
                    let _ = mode.pipeline_slot(&FAILED_PIPE).set(format!("{name}: {err}"));
                    None
                }
            })
            .as_ref()
    }

    fn make(&self, device: &ID3D12Device, hdr: bool, rcas: bool) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let hlsl = if rcas {
            format!("#define LARP_RCAS_HDR {}\n{RCAS}", u8::from(hdr))
        } else {
            source(hdr)
        };
        let code = crate::host::compile(&hlsl, s!("main"), s!("cs_5_1"))?;
        // SAFETY: the description points at the live code and root
        // signature through the call.
        unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
        }
    }

    /// Our texture for an output of `desc`: the one there is if it has the
    /// output's size, format and path, else a new one in COMMON or UAV.
    fn copy(&self, device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, hdr: bool, zero_copy: bool) -> Option<ID3D12Resource> {
        let mut copy = self.copy.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = copy.as_ref() {
            // SAFETY: a live resource.
            let d = unsafe { c.GetDesc() };
            if (d.Width, d.Height, d.Format) == (desc.Width, desc.Height, desc.Format)
                && (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS != D3D12_RESOURCE_FLAG_NONE) == zero_copy
            {
                return Some(c.clone());
            }
        }
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1 || desc.SampleDesc.Count != 1 {
            give_up(format!("the output is no plain 2D texture ({desc:?})"));
            return None;
        }
        if !usable(device, desc.Format) {
            give_up(format!("the output's format {} cannot be sampled and stored by shaders on this host", desc.Format.0));
            return None;
        }
        let made_desc = D3D12_RESOURCE_DESC {
            MipLevels: 1,
            Alignment: 0,
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: if zero_copy { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..*desc
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a texture in the state for its path.
        let result = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &made_desc,
                if zero_copy { D3D12_RESOURCE_STATE_UNORDERED_ACCESS } else { D3D12_RESOURCE_STATE_COMMON },
                None,
                &mut made,
            )
        };
        let made = match (result, made) {
            (Ok(()), Some(t)) => t,
            (result, _) => {
                if zero_copy {
                    tracing::warn!(?result, "sharpening: could not create DLSS scratch UAV; using legacy copy");
                    ZERO_COPY_FAILED.store(true, Relaxed);
                    return None;
                }
                give_up(format!("a copy of the output ({}x{}, format {}: {result:?})", desc.Width, desc.Height, desc.Format.0));
                return None;
            }
        };
        crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
        crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
        MADE.fetch_add(1, Relaxed);
        tracing::info!(
            size = format_args!("{}x{}", desc.Width, desc.Height),
            format = desc.Format.0,
            mode = if hdr { "linear HDR" } else { "SDR" },
            strength = strength(),
            "sharpening: a copy of the DLSS output made for its size and format"
        );
        *copy = Some(made.clone());
        Some(made)
    }
}

/// Whether shaders on the host can sample `format` and store to it through
/// a typed unordered access view.
fn usable(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32)
    };
    asked.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0 != 0
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
}

static ZERO_COPY_FAILED: AtomicBool = AtomicBool::new(false);

/// One pair of shader-visible descriptors until the submitted list retires.
/// With #5499 off the original ring remains the baseline.
struct SlotLease {
    pass: &'static Pass,
    slot: u32,
}

fn take_slot(free: &AtomicU32) -> Option<u32> {
    let bits = free.fetch_update(AcqRel, Relaxed, |bits| {
        (bits != 0).then(|| bits & (bits - 1))
    }).ok()?;
    Some(bits.trailing_zeros() * 2)
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        self.pass.free_slots.fetch_or(1 << (self.slot / 2), Release);
    }
}

/// Snapshot algorithm, color mode, strength and resources before redirecting NGX.
pub(crate) struct Prepared {
    device: &'static ID3D12Device,
    output: ID3D12Resource,
    pass: &'static Pass,
    pipeline: &'static ID3D12PipelineState,
    copy: ID3D12Resource,
    desc: D3D12_RESOURCE_DESC,
    mode: SharpenMode,
    strength: f32,
    zero_copy: bool,
    lease: Option<SlotLease>,
}

impl Prepared {
    pub(crate) fn dlss_output(&self, output: *mut c_void) -> *mut c_void {
        if self.zero_copy { self.copy.as_raw() } else { output }
    }

    pub(crate) fn keep_on(&self, list: &HostList) {
        list.keep(&self.copy);
        if self.zero_copy {
            list.keep(&self.output);
        }
    }

    /// A failed NGX evaluation may have recorded work or changed its scratch
    /// state. Keep it alive on that list and avoid reusing it for the run.
    pub(crate) fn evaluation_failed(&self) {
        if self.zero_copy {
            ZERO_COPY_FAILED.store(true, Relaxed);
        }
    }
}

fn eligible(desc: &D3D12_RESOURCE_DESC, upscale: [u32; 2]) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1
        && desc.Width == u64::from(upscale[0])
        && desc.Height == upscale[1]
        && desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS != D3D12_RESOURCE_FLAG_NONE
        && desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS == D3D12_RESOURCE_FLAG_NONE
}

pub(crate) fn prepare(output: *mut c_void, hdr: bool, upscale: [u32; 2], allow_zero_copy: bool) -> Option<Prepared> {
    LAST_DLSS.store(crate::frame::current().max(1), Relaxed);
    HDR.store(hdr, Relaxed);
    let strength = strength();
    let mode = SHARPENER.dispatch_mode(hdr, strength)?;
    if GIVEN_UP.get().is_some() {
        return None;
    }
    // SAFETY: the host texture of the title's output, alive while the
    // title's resource is, through this call.
    let output = unsafe { ID3D12Resource::from_raw_borrowed(&output) }?;
    let host = crate::host::host()?;
    let pass = pass(&host.device)?;
    let pipeline = pass.pipeline(&host.device, mode)?;
    // SAFETY: a live resource.
    let desc = unsafe { output.GetDesc() };
    let zero_copy = allow_zero_copy && !ZERO_COPY_FAILED.load(Relaxed) && eligible(&desc, upscale);
    let (copy, zero_copy) = if zero_copy {
        match pass.copy(&host.device, &desc, hdr, true) {
            Some(copy) => (copy, true),
            None => (pass.copy(&host.device, &desc, hdr, false)?, false),
        }
    } else {
        (pass.copy(&host.device, &desc, hdr, false)?, false)
    };
    let lease = if allow_zero_copy {
        let Some(slot) = take_slot(&pass.free_slots) else {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!("sharpening: all descriptor pairs still in flight; leaving DLSS output unsharpened for this dispatch");
            }
            return None;
        };
        Some(SlotLease { pass, slot })
    } else {
        None
    };
    Some(Prepared { device: &host.device, output: output.clone(), pass, pipeline, copy, desc, mode, strength, zero_copy, lease })
}

/// Legacy path: preparation remains after a successful evaluation when #5499 is off.
pub(crate) fn record(list: &HostList, state: &mut crate::draw::State, output: *mut c_void, hdr: bool) {
    if let Some(prepared) = prepare(output, hdr, [0, 0], false) {
        prepared.keep_on(list);
        record_prepared(list, state, prepared);
    }
}

/// Record the selected sharpener after NGX, using the same mode snapshot.
pub(crate) fn record_prepared(list: &HostList, state: &mut crate::draw::State, prepared: Prepared) {
    let Prepared { device, output, pass, pipeline, copy, desc, mode, strength, zero_copy, lease } = prepared;
    let output = &output;
    let hdr = mode.hdr;
    let (width, height) = (desc.Width as u32, desc.Height);
    let constants = mode.constants(strength, width, height);
    let (constant_count, constant_ptr) = constants.root_values();
    let block = mode.block();
    let name = mode.name();
    let slot = match lease {
        Some(lease) => {
            let slot = lease.slot;
            list.hold(Box::new(lease));
            slot
        }
        None => pass.next.fetch_add(1, Relaxed) % (VIEWS / 2) * 2,
    };
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + at) * pass.step) as usize };
    let read = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: desc.Format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let write = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: desc.Format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let location = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    crate::cardzones::own(list, if mode.rcas { "layer: RCAS sharpening of DLSS's picture" } else { "layer: NIS sharpening of DLSS's picture" });
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("{name} sharpening: {}", if zero_copy { "DLSS scratch UAV sharpened directly" } else { "DLSS output copied and sharpened" }));
    let l = &list.list;
    // SAFETY: an open list; slots of our heap; the output, live, and our
    // texture, which the list keeps; our heap, root signature and pipeline,
    // live as long as the process; constants of the root signature's count.
    unsafe {
        device.CreateShaderResourceView(&copy, Some(&read), cpu(0));
        crate::shows::wrote(cpu(0), Some(&copy), "as the sharpening input");
        device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&write), cpu(1));
        crate::shows::wrote(cpu(1), Some(output), "as the sharpening output");
        if zero_copy {
            // NGX's documented contract uses legacy resource states, and
            // it may transition the scratch internally. Keep the scratch
            // on legacy barriers; mixing enhanced and legacy transitions
            // on one subresource requires a COMMON interop transition.
            l.ResourceBarrier(&[crate::host::transition(
                &copy, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            let output_ready = crate::barriers::uav_to_compute_uav(output, FIRST);
            crate::barriers::record_textures(l, &[output_ready]);
        } else {
            let [output_there, output_back] = crate::barriers::around(output, FIRST, LAYOUT_UNORDERED_ACCESS, ACCESS_COPY_SOURCE);
            let [copy_there, copy_back] = crate::barriers::around(&copy, FIRST, LAYOUT_COMMON, ACCESS_COPY_DEST);
            crate::barriers::record_textures(l, &[output_there, copy_there]);
            l.CopyTextureRegion(&location(&copy), 0, 0, 0, &location(output), None);
            crate::barriers::record_textures(l, &[output_back, copy_back]);
        }
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(pipeline);
        l.SetComputeRoot32BitConstants(0, constant_count, constant_ptr, 0);
        l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) });
        l.Dispatch(width.div_ceil(block), height.div_ceil(block), 1);
        if zero_copy {
            l.ResourceBarrier(&[crate::host::transition(
                &copy, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }
    state.after_foreign(list);
    PASSES.fetch_add(1, Relaxed);
    static FIRST_RECORDED: [AtomicBool; 8] = [const { AtomicBool::new(false) }; 8];
    if !FIRST_RECORDED[mode.index() + 4 * usize::from(zero_copy)].swap(true, Relaxed) {
        tracing::info!(name, hdr, width, height, strength, zero_copy, "sharpening: mode recorded after DLSS");
    }
}

/// For the settings menu: which sharpener runs, or why none.
pub fn status() -> String {
    if strength() <= 0.0 {
        return larp_core::i18n::text("status.sharpen_off").to_owned();
    }
    let mode = SHARPENER.mode(HDR.load(Relaxed));
    let rcas = mode.rcas;
    match crate::dlss::upscaler() {
        crate::dlss::DLSS => {
            if let Some(why) = GIVEN_UP.get() {
                return larp_core::i18n::format("status.sharpen_failed", &[why]);
            }
            if LAST_DLSS.load(Relaxed) == 0 {
                let key = if rcas { "status.sharpen_rcas" } else { "status.sharpen_nis" };
                return larp_core::i18n::text(key).to_owned();
            }
            if let Some(why) = mode.pipeline_slot(&FAILED_PIPE).get() {
                return larp_core::i18n::format("status.sharpen_failed", &[why]);
            }
            let mode = if mode.hdr { larp_core::i18n::text("status.sharpen_mode_hdr") } else { "SDR" };
            let key = if rcas { "status.sharpen_rcas_mode" } else { "status.sharpen_nis_mode" };
            larp_core::i18n::format(key, &[&mode])
        }
        crate::dlss::FSR => larp_core::i18n::text("status.sharpen_fsr").to_owned(),
        _ => larp_core::i18n::text("status.sharpen_title_unsupported").to_owned(),
    }
}

/// The report's line (diagnostics builds), once DLSS has evaluated.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if LAST_DLSS.load(Relaxed) == 0 {
        return;
    }
    tracing::debug!(
        "  sharpening (DLSS output) per frame: {:.2} passes; strength {:.2}; since the start {} copies of the \
         output made{}",
        PASSES.swap(0, Relaxed) as f64 / frames,
        strength(),
        MADE.load(Relaxed),
        GIVEN_UP.get().map_or(String::new(), |why| format!("; given up: {why}")),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::core::s;

    #[test]
    fn zero_copy_requires_the_exact_single_subresource_output() {
        let mut desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1920,
            Height: 1080,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        assert!(eligible(&desc, [1920, 1080]));
        assert!(!eligible(&desc, [1280, 720]));
        desc.MipLevels = 2;
        assert!(!eligible(&desc, [1920, 1080]));
        desc.MipLevels = 1;
        desc.DepthOrArraySize = 2;
        assert!(!eligible(&desc, [1920, 1080]));
        desc.DepthOrArraySize = 1;
        desc.SampleDesc.Count = 2;
        assert!(!eligible(&desc, [1920, 1080]));
        desc.SampleDesc.Count = 1;
        desc.Flags = D3D12_RESOURCE_FLAG_NONE;
        assert!(!eligible(&desc, [1920, 1080]));
    }

    #[test]
    fn descriptor_pairs_never_wrap_over_in_flight_pairs() {
        let free = AtomicU32::new(u32::MAX);
        for i in 0..(VIEWS / 2) {
            assert_eq!(take_slot(&free), Some(i * 2));
        }
        assert_eq!(take_slot(&free), None);
        free.fetch_or(1 << 7, Relaxed);
        assert_eq!(take_slot(&free), Some(14));
        assert_eq!(take_slot(&free), None);
    }

    #[test]
    fn rcas_shaders_compile_for_sdr_and_hdr() {
        for hdr in [false, true] {
            let source = format!("#define LARP_RCAS_HDR {}\n{RCAS}", u8::from(hdr));
            let bytecode = crate::host::compile(&source, s!("main"), s!("cs_5_1"))
                .unwrap_or_else(|err| panic!("RCAS compile failed (HDR {hdr}): {err}"));
            assert!(bytecode.starts_with(b"DXBC"));
        }
    }

    #[test]
    fn live_sharpener_switch_selects_cached_pipeline_and_matching_constants() {
        let selection = SharpenerSelection::new();
        let slots: [OnceLock<u32>; 4] = std::array::from_fn(|_| OnceLock::new());
        let mut next = 0;
        let mut pipeline = |mode: SharpenMode| {
            *mode.pipeline_slot(&slots).get_or_init(|| {
                next += 1;
                next
            })
        };
        let strength = 0.375_f32;
        let (width, height) = (2560, 1440);
        // Warm both NIS modes before switching, as when changing the menu
        // after DLSS has already run. Keep both RCAS slots alive afterward.
        let nis_sdr = pipeline(selection.dispatch_mode(false, strength).unwrap());
        let nis_hdr = pipeline(selection.dispatch_mode(true, strength).unwrap());
        for (hdr, expected_nis) in [(false, nis_sdr), (true, nis_hdr)] {
            selection.set_rcas(true);
            let mode = selection.dispatch_mode(hdr, strength).unwrap();
            let rcas = pipeline(mode);
            assert_ne!(rcas, expected_nis);
            let constants = mode.constants(strength, width, height);
            assert_eq!(constants.root_values().0, 4);
            assert!(matches!(constants, DispatchConstants::Rcas(words)
                if words == [strength.to_bits(), width, height, 0]));
            assert_eq!((mode.name(), mode.block()), ("RCAS", 8));
            assert!(selection.dispatch_mode(hdr, 0.0).is_none());

            selection.set_rcas(false);
            let mode = selection.dispatch_mode(hdr, strength).unwrap();
            assert_eq!(pipeline(mode), expected_nis);
            let constants = mode.constants(strength, width, height);
            assert_eq!(constants.root_values().0, 28);
            assert!(matches!(constants, DispatchConstants::Nis(values)
                if values.input_viewport == [0, 0, width, height]
                    && values.sharp_start_y == if hdr { 0.3 } else { 0.45 }));
            assert_eq!((mode.name(), mode.block()), ("NIS", 32));
            assert!(selection.dispatch_mode(hdr, 0.0).is_none());

            selection.set_rcas(true);
            assert_eq!(pipeline(selection.dispatch_mode(hdr, strength).unwrap()), rcas);
            selection.set_rcas(false);
        }
        assert_eq!(next, 4, "four distinct pipeline slots initialized once");
    }

    fn make_texture(
        device: &ID3D12Device,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        initial: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: flags,
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain texture creation on live device.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, initial, None, &mut res)
                .expect("CreateCommittedResource texture");
        }
        res.expect("texture")
    }

    fn make_buffer(device: &ID3D12Device, bytes: u64, heap_type: D3D12_HEAP_TYPE, initial: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain buffer creation on live device.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, initial, None, &mut res)
                .expect("CreateCommittedResource buffer");
        }
        res.expect("buffer")
    }

    fn aligned_row_pitch(width: u32, bpp: u32) -> u32 {
        (width * bpp).div_ceil(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
    }

    fn upload_rgba8(host: &crate::host::Host, dst: &ID3D12Resource, dst_state: D3D12_RESOURCE_STATES, width: u32, height: u32, data: &[u8]) {
        let row_pitch = aligned_row_pitch(width, 4);
        let total = u64::from(row_pitch) * u64::from(height);
        let upload = make_buffer(&host.device, total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        // SAFETY: valid mapped upload buffer.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).expect("map upload");
            let dst_slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), total as usize);
            for y in 0..height as usize {
                let src_row = &data[y * (width as usize * 4)..(y + 1) * (width as usize * 4)];
                let dst_row = &mut dst_slice[y * row_pitch as usize..y * row_pitch as usize + width as usize * 4];
                dst_row.copy_from_slice(src_row);
            }
            upload.Unmap(0, None);
        }
        let list = host.new_list().expect("upload list");
        let l = &list.list;
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(upload.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: width,
                        Height: height,
                        Depth: 1,
                        RowPitch: row_pitch,
                    },
                },
            },
        };
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: valid live resources and command list.
        unsafe {
            if dst_state != D3D12_RESOURCE_STATE_COPY_DEST {
                l.ResourceBarrier(&[crate::host::transition(dst, dst_state, D3D12_RESOURCE_STATE_COPY_DEST)]);
            }
            l.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            if dst_state != D3D12_RESOURCE_STATE_COPY_DEST {
                l.ResourceBarrier(&[crate::host::transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, dst_state)]);
            }
            std::mem::ManuallyDrop::drop(&mut { src_loc }.pResource);
            std::mem::ManuallyDrop::drop(&mut { dst_loc }.pResource);
        }
        list.keep(&upload);
        list.close();
        host.execute(&[&list]);
    }

    fn readback_rgba8(host: &crate::host::Host, src: &ID3D12Resource, src_state: D3D12_RESOURCE_STATES, width: u32, height: u32) -> Vec<u8> {
        let row_pitch = aligned_row_pitch(width, 4);
        let total = u64::from(row_pitch) * u64::from(height);
        let rb = make_buffer(&host.device, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        let list = host.new_list().expect("readback list");
        let l = &list.list;
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(rb.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: width,
                        Height: height,
                        Depth: 1,
                        RowPitch: row_pitch,
                    },
                },
            },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(src.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: valid live resources and command list.
        unsafe {
            l.ResourceBarrier(&[crate::host::transition(src, src_state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            l.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            l.ResourceBarrier(&[crate::host::transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, src_state)]);
            std::mem::ManuallyDrop::drop(&mut { dst_loc }.pResource);
            std::mem::ManuallyDrop::drop(&mut { src_loc }.pResource);
        }
        list.keep(&rb);
        list.close();
        host.execute(&[&list]);

        let mut out = vec![0u8; (width * height * 4) as usize];
        // SAFETY: GPU execution finished; valid readback mapping.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut ptr)).expect("map readback");
            let src_slice = std::slice::from_raw_parts(ptr.cast::<u8>(), total as usize);
            for y in 0..height as usize {
                let src_row = &src_slice[y * row_pitch as usize..y * row_pitch as usize + width as usize * 4];
                let dst_row = &mut out[y * (width as usize * 4)..(y + 1) * (width as usize * 4)];
                dst_row.copy_from_slice(src_row);
            }
            rb.Unmap(0, None);
        }
        out
    }

    // Adapted from upstream #5499 (8b5790f): execute our real copy and
    // zero-copy paths on the same input, rather than a second mock sharpener.
    // Upload simulates NGX output; this is not a real-NGX validation.
    #[test]
    #[ignore = "requires a D3D12 device; run explicitly and serially"]
    fn live_zero_copy_matches_legacy_nis_and_rcas_on_hardware() {
        let host = crate::host::host().expect("D3D12 host");
        let (w, h) = (256u32, 256u32);
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut pattern = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let edge = if ((x / 16) + (y / 16)) % 2 == 0 { 180u8 } else { 60u8 };
                pattern[i] = edge + (x & 31) as u8;
                pattern[i + 1] = edge + (y & 31) as u8;
                pattern[i + 2] = if (x + y) % 7 == 0 { 220 } else { 80 };
                pattern[i + 3] = 255;
            }
        }
        ask(0.5);
        for rcas in [false, true] {
            ask_rcas(rcas);
            let mut results = Vec::new();
            for zero_copy in [false, true] {
                let output = make_texture(
                    &host.device, w, h, format, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let prepared = prepare(output.as_raw(), false, [w, h], zero_copy)
                    .expect("prepare sharpening");
                assert_eq!(prepared.zero_copy, zero_copy);
                let input = if zero_copy { &prepared.copy } else { &output };
                upload_rgba8(host, input, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, w, h, &pattern);
                let list = host.new_list().expect("sharpening list");
                let mut state = crate::draw::State::default();
                prepared.keep_on(&list);
                record_prepared(&list, &mut state, prepared);
                list.close();
                host.execute(&[&list]);
                results.push(readback_rgba8(host, &output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, w, h));
            }
            assert_ne!(results[0], pattern, "sharpener must change input (RCAS={rcas})");
            assert_eq!(results[0], results[1], "zero-copy must match legacy (RCAS={rcas})");
        }
        // Verify real HDR pipeline/resource creation too.
        for rcas in [false, true] {
            ask_rcas(rcas);
            let out = make_texture(
                &host.device, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let prepared = prepare(out.as_raw(), true, [w, h], true).expect("HDR zero-copy");
            assert!(prepared.zero_copy);
            assert_eq!(prepared.mode, SharpenMode { hdr: true, rcas });
            // Do not dispatch on uninitialized data: actual HDR readback is a separate hardware check.
        }
        ask(0.0);
        ask_rcas(false);
    }
}
