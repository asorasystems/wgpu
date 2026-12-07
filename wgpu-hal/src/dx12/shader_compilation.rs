use alloc::{string::String, vec::Vec};
use core::ffi::CStr;
use std::path::PathBuf;

use crate::auxil::dxgi::result::HResult;
use crate::auxil::dyn_lib::DynLib;
use thiserror::Error;
use windows::{
    core::{Interface, PCSTR, PCWSTR},
    Win32::Graphics::Direct3D::{Dxc, Fxc, ID3DBlob, D3D_SHADER_MACRO},
};

pub(super) enum CompilerContainer {
    Fxc(CompilerFxc),
    DynamicDxc(CompilerDynamicDxc),
    #[cfg_attr(not(static_dxc), allow(unused))]
    StaticDxc(CompilerStaticDxc),
}

pub(super) struct CompilerFxc {
    fxc: FxcLib,
    /// The file version of the loaded `d3dcompiler_47.dll`, `None` where it could not be read.
    /// FXC has no version API, and the system's copy changes with Windows updates under the
    /// same name.
    version: Option<u64>,
}

pub(super) struct CompilerDynamicDxc {
    max_shader_model: wgt::DxcShaderModel,
    version: DxcVersion,
    compiler: Dxc::IDxcCompiler3,
    // Has to be held onto for the lifetime of the device otherwise shaders will fail to compile.
    // Only needed when using dynamic linking.
    _dxc: DxcLib,
}

pub(super) struct CompilerStaticDxc {
    max_shader_model: wgt::DxcShaderModel,
    version: DxcVersion,
    compiler: Dxc::IDxcCompiler3,
}

/// The version a DXC answers: the major and minor version from `IDxcVersionInfo` (1.0 where
/// it is not there), and what names its build. DXC's releases share a major and minor version
/// across builds whose output differs (1.8.2405 and 1.8.2407 both answer 1.8), so only the
/// build tells them apart.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DxcVersion {
    major: u32,
    minor: u32,
    /// `None` where DXC reports neither a commit nor a version string.
    build: Option<DxcBuild>,
}

/// What names a DXC build.
#[derive(Clone, Debug, PartialEq, Eq)]
enum DxcBuild {
    /// The number of commits and the commit's hash, from `IDxcVersionInfo2`.
    Commit { count: u32, hash: Vec<u8> },
    /// The full version string from `IDxcVersionInfo3` (such as `1.7.2308.0`), for a DXC
    /// without `IDxcVersionInfo2`, as the statically linked one is.
    VersionString(Vec<u8>),
}

#[derive(Debug, Error)]
pub(super) enum GetContainerError {
    #[error(transparent)]
    Device(#[from] crate::DeviceError),
    #[error("Failed to load {0}: {1}")]
    FailedToLoad(&'static str, libloading::Error),
}

impl CompilerContainer {
    pub(super) fn new_fxc() -> Result<Self, GetContainerError> {
        FxcLib::new_dynamic().map(|fxc| {
            Self::Fxc(CompilerFxc {
                fxc,
                version: fxc_file_version(),
            })
        })
    }

    pub(super) fn new_dynamic_dxc(dxc_path: PathBuf) -> Result<Self, GetContainerError> {
        let dxc = DxcLib::new_dynamic(dxc_path)
            .map_err(|e| GetContainerError::FailedToLoad("dxcompiler.dll", e))?;

        let compiler = dxc.create_instance::<Dxc::IDxcCompiler3>()?;

        let version = dxc_version(&compiler);

        Ok(Self::DynamicDxc(CompilerDynamicDxc {
            max_shader_model: wgt::DxcShaderModel::from_dxc_version(version.major, version.minor),
            version,
            compiler,
            _dxc: dxc,
        }))
    }

    /// Creates a [`CompilerContainer`] that delegates to the statically-linked version of DXC.
    pub(super) fn new_static_dxc() -> Result<CompilerContainer, crate::DeviceError> {
        #[cfg(static_dxc)]
        {
            unsafe {
                let compiler = dxc_create_instance::<Dxc::IDxcCompiler3>(|clsid, iid, ppv| {
                    windows_core::HRESULT(mach_dxcompiler_rs::DxcCreateInstance(
                        clsid.cast(),
                        iid.cast(),
                        ppv,
                    ))
                })?;

                Ok(CompilerContainer::StaticDxc(CompilerStaticDxc {
                    max_shader_model: wgt::DxcShaderModel::V6_7,
                    version: dxc_version(&compiler),
                    compiler,
                }))
            }
        }
        #[cfg(not(static_dxc))]
        {
            panic!("Attempted to create a static DXC shader compiler, but the static-dxc feature was not enabled")
        }
    }

    pub(super) fn max_shader_model(&self) -> Option<wgt::DxcShaderModel> {
        match *self {
            CompilerContainer::Fxc(..) => None,
            CompilerContainer::DynamicDxc(CompilerDynamicDxc {
                max_shader_model, ..
            })
            | CompilerContainer::StaticDxc(CompilerStaticDxc {
                max_shader_model, ..
            }) => Some(max_shader_model),
        }
    }

    /// What a compiled shader's bytes depend on besides its source, entry point, stage and
    /// shader model: which compiler, its version, and the flags a device of these
    /// capabilities and features compiles with. `None` where the compiler's version cannot
    /// be read (FXC's file version, DXC's build), so no pipeline cache data is trusted or
    /// written for it.
    pub(super) fn identity_for_cache(
        &self,
        private_caps: &super::PrivateCapabilities,
        features: wgt::Features,
    ) -> Option<Vec<u8>> {
        match self {
            CompilerContainer::Fxc(CompilerFxc { version, .. }) => {
                Some(fxc_identity((*version)?, fxc_compile_flags(private_caps)))
            }
            CompilerContainer::DynamicDxc(CompilerDynamicDxc { version, .. })
            | CompilerContainer::StaticDxc(CompilerStaticDxc { version, .. }) => {
                dxc_identity(version, &dxc_device_args(private_caps, features))
            }
        }
    }

    pub(super) fn compile(
        &self,
        device: &super::Device,
        source: &str,
        source_name: Option<&CStr>,
        raw_ep: &str,
        stage_bit: wgt::ShaderStages,
        full_stage: &str,
    ) -> Result<super::CompiledShader, crate::PipelineError> {
        match self {
            CompilerContainer::Fxc(CompilerFxc { fxc, .. }) => compile_fxc(
                device,
                source,
                source_name,
                raw_ep,
                stage_bit,
                full_stage,
                fxc,
            ),
            CompilerContainer::DynamicDxc(CompilerDynamicDxc { compiler, .. })
            | CompilerContainer::StaticDxc(CompilerStaticDxc { compiler, .. }) => compile_dxc(
                device,
                source,
                source_name,
                raw_ep,
                stage_bit,
                full_stage,
                compiler,
            ),
        }
    }
}

type D3DCompileFn = unsafe extern "system" fn(
    psrcdata: *const core::ffi::c_void,
    srcdatasize: usize,
    psourcename: PCSTR,
    pdefines: *const D3D_SHADER_MACRO,
    pinclude: *mut core::ffi::c_void,
    pentrypoint: PCSTR,
    ptarget: PCSTR,
    flags1: u32,
    flags2: u32,
    ppcode: *mut *mut core::ffi::c_void,
    pperrormsgs: *mut *mut core::ffi::c_void,
) -> windows_core::HRESULT;

#[derive(Debug)]
struct FxcLib {
    // `d3dcompile_fn` points into `_lib`, so `_lib` must be held for as long
    // as we want to keep compiling shaders with FXC.
    _lib: DynLib,
    d3dcompile_fn: D3DCompileFn,
}

impl FxcLib {
    const PATH: &str = "d3dcompiler_47.dll";

    fn new_dynamic() -> Result<Self, GetContainerError> {
        unsafe {
            let lib = DynLib::new(Self::PATH)
                .map_err(|e| GetContainerError::FailedToLoad(FxcLib::PATH, e))?;
            let d3dcompile_fn: D3DCompileFn = *lib.get::<D3DCompileFn>(c"D3DCompile".to_bytes())?;

            Ok(Self {
                _lib: lib,
                d3dcompile_fn,
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compile(
        &self,
        source: &str,
        source_name: Option<&CStr>,
        raw_ep: &str,
        full_stage: &str,
        compile_flags: u32,
        shader_data: &mut Option<ID3DBlob>,
        error: &mut Option<ID3DBlob>,
    ) -> Result<windows_core::Result<()>, crate::DeviceError> {
        unsafe {
            let raw_ep = alloc::ffi::CString::new(raw_ep).unwrap();
            let full_stage = alloc::ffi::CString::new(full_stage).unwrap();

            // If no name has been set, D3DCompile wants the null pointer.
            let source_name = source_name
                .map(|cstr| cstr.as_ptr().cast())
                .unwrap_or(core::ptr::null());

            let shader_data: *mut Option<ID3DBlob> = shader_data;
            let error: *mut Option<ID3DBlob> = error;

            {
                profiling::scope!("Fxc::D3DCompile");
                Ok((self.d3dcompile_fn)(
                    source.as_ptr().cast(),
                    source.len(),
                    PCSTR(source_name),
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    PCSTR(raw_ep.as_ptr().cast()),
                    PCSTR(full_stage.as_ptr().cast()),
                    compile_flags,
                    0,
                    shader_data.cast(),
                    error.cast(),
                )
                .ok())
            }
        }
    }
}

fn compile_fxc(
    device: &super::Device,
    source: &str,
    source_name: Option<&CStr>,
    raw_ep: &str,
    stage_bit: wgt::ShaderStages,
    full_stage: &str,
    fxc: &FxcLib,
) -> Result<super::CompiledShader, crate::PipelineError> {
    profiling::scope!("compile_fxc");
    let compile_flags = fxc_compile_flags(&device.shared.private_caps);

    let mut shader_data = None;
    let mut error = None;
    let hr = fxc.compile(
        source,
        source_name,
        raw_ep,
        full_stage,
        compile_flags,
        &mut shader_data,
        &mut error,
    )?;

    match hr {
        Ok(()) => {
            let shader_data = super::D3DBlob(shader_data.unwrap());
            Ok(unsafe { shader_data.as_slice() }.into())
        }
        Err(e) => {
            let mut full_msg = format!("FXC D3DCompile error ({e})");
            if let Some(error) = error {
                use core::fmt::Write as _;
                let message = unsafe {
                    core::slice::from_raw_parts(
                        error.GetBufferPointer().cast(),
                        error.GetBufferSize(),
                    )
                };
                let _ = write!(full_msg, ": {}", String::from_utf8_lossy(message));
            }
            Err(crate::PipelineError::Linkage(stage_bit, full_msg))
        }
    }
}

/// The flags FXC compiles with on a device of these capabilities.
fn fxc_compile_flags(private_caps: &super::PrivateCapabilities) -> u32 {
    fxc_compile_flags_of(private_caps.instance_flags)
}

/// The flags FXC compiles with under these instance flags.
fn fxc_compile_flags_of(instance_flags: wgt::InstanceFlags) -> u32 {
    let mut compile_flags = Fxc::D3DCOMPILE_ENABLE_STRICTNESS;
    if instance_flags.contains(wgt::InstanceFlags::DEBUG) {
        compile_flags |= Fxc::D3DCOMPILE_DEBUG | Fxc::D3DCOMPILE_SKIP_OPTIMIZATION;
    }
    compile_flags
}

/// FXC's identity for a pipeline cache: its file version and the flags it compiles with.
fn fxc_identity(version: u64, compile_flags: u32) -> Vec<u8> {
    let mut identity = Vec::with_capacity(15);
    identity.extend_from_slice(b"fxc");
    identity.extend_from_slice(&version.to_le_bytes());
    identity.extend_from_slice(&compile_flags.to_le_bytes());
    identity
}

/// DXC's identity for a pipeline cache: its version and the arguments a device hands it
/// besides the shader's own. `None` where nothing names DXC's build.
fn dxc_identity(version: &DxcVersion, device_args: &[PCWSTR]) -> Option<Vec<u8>> {
    let (kind, count, name) = match version.build.as_ref()? {
        DxcBuild::Commit { count, hash } => (b'c', *count, hash),
        DxcBuild::VersionString(string) => (b's', 0, string),
    };
    let mut identity = Vec::with_capacity(24 + name.len());
    identity.extend_from_slice(b"dxc");
    identity.extend_from_slice(&version.major.to_le_bytes());
    identity.extend_from_slice(&version.minor.to_le_bytes());
    identity.push(kind);
    identity.extend_from_slice(&count.to_le_bytes());
    identity.extend_from_slice(&(name.len() as u32).to_le_bytes());
    identity.extend_from_slice(name);
    identity.extend_from_slice(&(device_args.len() as u32).to_le_bytes());
    for arg in device_args {
        // SAFETY: every argument comes from `dxc_device_args`, a static nul-terminated string.
        let arg = unsafe { arg.as_wide() };
        identity.extend_from_slice(&(arg.len() as u32).to_le_bytes());
        identity.extend(arg.iter().flat_map(|unit| unit.to_le_bytes()));
    }
    Some(identity)
}

/// The arguments DXC is handed on a device of these capabilities and features, besides the
/// shader's name, entry point, target and the fixed language options.
fn dxc_device_args(
    private_caps: &super::PrivateCapabilities,
    features: wgt::Features,
) -> arrayvec::ArrayVec<PCWSTR, 3> {
    dxc_device_args_of(dxc_debug_info(private_caps), features)
}

fn dxc_device_args_of(debug_info: bool, features: wgt::Features) -> arrayvec::ArrayVec<PCWSTR, 3> {
    let mut args = arrayvec::ArrayVec::new_const();
    if debug_info {
        args.push(Dxc::DXC_ARG_DEBUG);
        args.push(Dxc::DXC_ARG_SKIP_OPTIMIZATIONS);
    }
    if features.intersects(wgt::Features::SHADER_F16 | wgt::Features::SHADER_I16) {
        args.push(windows::core::w!("-enable-16bit-types"));
    }
    args
}

/// Whether DXC compiles with debug information and without optimizations on a device of
/// these capabilities.
fn dxc_debug_info(private_caps: &super::PrivateCapabilities) -> bool {
    private_caps
        .instance_flags
        .contains(wgt::InstanceFlags::DEBUG)
        && !private_caps.workarounds.avoid_shader_debug_info
}

/// The version DXC answers. DXC 1.0 didn't support `IDxcVersionInfo`, so if the cast fails it
/// is taken to be 1.0. Its build is named by the commit `IDxcVersionInfo2` reports, or else by
/// the version string `IDxcVersionInfo3` reports.
fn dxc_version(compiler: &Dxc::IDxcCompiler3) -> DxcVersion {
    let (mut major, mut minor) = (1, 0);
    if let Ok(version_info) = compiler.cast::<Dxc::IDxcVersionInfo>() {
        unsafe {
            version_info.GetVersion(&mut major, &mut minor).unwrap();
        }
    }
    let commit = || {
        let version_info = compiler.cast::<Dxc::IDxcVersionInfo2>().ok()?;
        let mut count = 0;
        let mut hash: *mut i8 = core::ptr::null_mut();
        unsafe { version_info.GetCommitInfo(&mut count, &mut hash) }.ok()?;
        let hash = unsafe { taken_string(hash) }?;
        Some(DxcBuild::Commit { count, hash })
    };
    let version_string = || {
        let version_info = compiler.cast::<Dxc::IDxcVersionInfo3>().ok()?;
        let string = unsafe { version_info.GetCustomVersionString() }.ok()?;
        unsafe { taken_string(string) }.map(DxcBuild::VersionString)
    };
    DxcVersion {
        major,
        minor,
        build: commit().or_else(version_string),
    }
}

/// The bytes of a string DXC allocated with `CoTaskMemAlloc` and left to the caller to free,
/// which this frees; `None` for a null pointer.
///
/// # Safety
///
/// `string` is null or a nul-terminated string allocated with `CoTaskMemAlloc`, used nowhere
/// else.
unsafe fn taken_string(string: *mut i8) -> Option<Vec<u8>> {
    if string.is_null() {
        return None;
    }
    let bytes = unsafe { CStr::from_ptr(string) }.to_bytes().to_vec();
    unsafe { windows::Win32::System::Com::CoTaskMemFree(Some(string.cast_const().cast())) };
    Some(bytes)
}

/// The file version of the `d3dcompiler_47.dll` this process has loaded, as Dawn reads it:
/// the module's path, then its fixed file information. `None` where any step fails.
fn fxc_file_version() -> Option<u64> {
    use windows::Win32::{
        Storage::FileSystem::{
            GetFileVersionInfoSizeW, GetFileVersionInfoW, VerQueryValueW, VS_FIXEDFILEINFO,
        },
        System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW},
    };

    let name = OPCWSTR::new(FxcLib::PATH);
    let module = unsafe { GetModuleHandleW(name.ptr()) }.ok()?;
    let mut path = alloc::vec![0u16; 32_768];
    let length = unsafe { GetModuleFileNameW(Some(module), &mut path) } as usize;
    if length == 0 || length >= path.len() {
        return None;
    }
    path.truncate(length);
    path.push(0);
    let path = PCWSTR(path.as_ptr());

    let size = unsafe { GetFileVersionInfoSizeW(path, None) };
    if size == 0 {
        return None;
    }
    let mut data = alloc::vec![0u8; size as usize];
    unsafe { GetFileVersionInfoW(path, None, size, data.as_mut_ptr().cast()) }.ok()?;

    let mut fixed: *mut core::ffi::c_void = core::ptr::null_mut();
    let mut fixed_length = 0u32;
    let found = unsafe {
        VerQueryValueW(
            data.as_ptr().cast(),
            windows::core::w!("\\"),
            &mut fixed,
            &mut fixed_length,
        )
    };
    if !found.as_bool()
        || fixed.is_null()
        || (fixed_length as usize) < size_of::<VS_FIXEDFILEINFO>()
    {
        return None;
    }
    // `VerQueryValueW` answers a pointer into `data`, which outlives this read; the
    // structure has no alignment beyond `u32`'s, which the version block keeps.
    let fixed = unsafe { fixed.cast::<VS_FIXEDFILEINFO>().read_unaligned() };
    Some((u64::from(fixed.dwFileVersionMS) << 32) | u64::from(fixed.dwFileVersionLS))
}

trait DxcObj: Interface {
    const CLSID: windows::core::GUID;
}
impl DxcObj for Dxc::IDxcCompiler3 {
    const CLSID: windows::core::GUID = Dxc::CLSID_DxcCompiler;
}
impl DxcObj for Dxc::IDxcUtils {
    const CLSID: windows::core::GUID = Dxc::CLSID_DxcUtils;
}
impl DxcObj for Dxc::IDxcValidator {
    const CLSID: windows::core::GUID = Dxc::CLSID_DxcValidator;
}

#[derive(Debug)]
struct DxcLib {
    lib: DynLib,
}

impl DxcLib {
    fn new_dynamic(lib_path: PathBuf) -> Result<Self, libloading::Error> {
        unsafe { DynLib::new(lib_path).map(|lib| Self { lib }) }
    }

    pub fn create_instance<T: DxcObj>(&self) -> Result<T, crate::DeviceError> {
        unsafe {
            type DxcCreateInstanceFn = unsafe extern "system" fn(
                rclsid: *const windows_core::GUID,
                riid: *const windows_core::GUID,
                ppv: *mut *mut core::ffi::c_void,
            )
                -> windows_core::HRESULT;

            let func: libloading::Symbol<DxcCreateInstanceFn> =
                self.lib.get(c"DxcCreateInstance".to_bytes())?;
            dxc_create_instance::<T>(|clsid, iid, ppv| func(clsid, iid, ppv))
        }
    }
}

/// Invokes the provided library function to create a DXC object.
unsafe fn dxc_create_instance<T: DxcObj>(
    f: impl Fn(
        *const windows_core::GUID,
        *const windows_core::GUID,
        *mut *mut core::ffi::c_void,
    ) -> windows_core::HRESULT,
) -> Result<T, crate::DeviceError> {
    let mut result__ = None;
    f(&T::CLSID, &T::IID, <*mut _>::cast(&mut result__))
        .ok()
        .into_device_result("DxcCreateInstance")?;
    result__.ok_or(crate::DeviceError::Unexpected)
}

/// Owned PCWSTR
#[allow(clippy::upper_case_acronyms)]
struct OPCWSTR {
    inner: Vec<u16>,
}

impl OPCWSTR {
    fn new(s: &str) -> Self {
        let mut inner: Vec<_> = s.encode_utf16().collect();
        inner.push(0);
        Self { inner }
    }

    fn ptr(&self) -> PCWSTR {
        PCWSTR(self.inner.as_ptr())
    }
}

fn get_output<T: Interface>(
    res: &Dxc::IDxcResult,
    kind: Dxc::DXC_OUT_KIND,
) -> Result<T, crate::DeviceError> {
    let mut result__: Option<T> = None;
    unsafe { res.GetOutput::<T>(kind, &mut None, <*mut _>::cast(&mut result__)) }
        .into_device_result("GetOutput")?;
    result__.ok_or(crate::DeviceError::Unexpected)
}

fn as_err_str(blob: &Dxc::IDxcBlobUtf8) -> Result<&str, crate::DeviceError> {
    let ptr = unsafe { blob.GetStringPointer() };
    let len = unsafe { blob.GetStringLength() };
    core::str::from_utf8(unsafe { core::slice::from_raw_parts(ptr.0, len) })
        .map_err(|_| crate::DeviceError::Unexpected)
}

fn compile_dxc(
    device: &crate::dx12::Device,
    source: &str,
    source_name: Option<&CStr>,
    raw_ep: &str,
    stage_bit: wgt::ShaderStages,
    full_stage: &str,
    compiler: &Dxc::IDxcCompiler3,
) -> Result<crate::dx12::CompiledShader, crate::PipelineError> {
    profiling::scope!("compile_dxc");

    let source_name = source_name
        .and_then(|cstr| cstr.to_str().ok())
        .and_then(sanitize_source_name);
    let source_name = source_name.as_deref().map(OPCWSTR::new);
    let raw_ep = OPCWSTR::new(raw_ep);
    let full_stage = OPCWSTR::new(full_stage);

    let mut compile_args = arrayvec::ArrayVec::<PCWSTR, 13>::new_const();

    if let Some(source_name) = source_name.as_ref() {
        compile_args.push(source_name.ptr())
    }

    compile_args.extend([
        windows::core::w!("-E"),
        raw_ep.ptr(),
        windows::core::w!("-T"),
        full_stage.ptr(),
        windows::core::w!("-HV"),
        windows::core::w!("2018"), // Use HLSL 2018, Naga doesn't supported 2021 yet.
        windows::core::w!("-no-warnings"),
        Dxc::DXC_ARG_ENABLE_STRICTNESS,
    ]);

    compile_args.extend(dxc_device_args(
        &device.shared.private_caps,
        device.features,
    ));

    let buffer = Dxc::DxcBuffer {
        Ptr: source.as_ptr().cast(),
        Size: source.len(),
        Encoding: Dxc::DXC_CP_UTF8.0,
    };

    let compile_res: Dxc::IDxcResult =
        unsafe { compiler.Compile(&buffer, Some(&compile_args), None) }
            .into_device_result("Compile")?;

    drop(compile_args);
    drop(source_name);
    drop(raw_ep);
    drop(full_stage);

    let err_blob = get_output::<Dxc::IDxcBlobUtf8>(&compile_res, Dxc::DXC_OUT_ERRORS)?;

    let len = unsafe { err_blob.GetStringLength() };
    if len != 0 {
        let err = as_err_str(&err_blob)?;
        return Err(crate::PipelineError::Linkage(
            stage_bit,
            format!("DXC compile error: {err}"),
        ));
    }

    let blob = get_output::<Dxc::IDxcBlob>(&compile_res, Dxc::DXC_OUT_OBJECT)?;

    let bytecode = unsafe {
        core::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    Ok(bytecode.into())
}

/// Prepare a shader module label for use as DXC's input file name.
///
/// `compile_dxc` passes this as the first positional argument, which DXC reads
/// as the input file's path. Characters that it would misread there are mapped
/// to `-`: control characters and exotic whitespace, path separators, and
/// colons, which DXC takes for a drive designator when the name has no
/// separator.
///
/// The result is anchored to the current directory, so that a label starting
/// with `-` cannot be parsed as a command-line flag. An empty label would leave
/// a bare `./`, which would error since it is a directory, so we drop those.
fn sanitize_source_name(name: &str) -> Option<String> {
    if name.is_empty() {
        return None;
    }

    let name: String = name
        .chars()
        .map(|c| {
            let unsafe_char = c.is_control()
                || std::path::is_separator(c)
                || c == ':'
                || (c.is_whitespace() && c != ' ');
            if unsafe_char {
                '-'
            } else {
                c
            }
        })
        .collect();

    Some(format!("./{name}"))
}

#[cfg(test)]
mod cache_identity_tests {
    use super::*;
    use crate::dx12::pipeline_cache::validation_key;

    #[test]
    fn the_validation_key_follows_the_compile_flags() {
        let key = |flags: wgt::InstanceFlags| {
            validation_key(
                &fxc_identity(0x000a_0000_4a61_0001, fxc_compile_flags_of(flags)),
                "5_1",
            )
        };
        assert_ne!(
            key(wgt::InstanceFlags::empty()),
            key(wgt::InstanceFlags::DEBUG)
        );
        // Validation alone changes nothing FXC is handed, so it shares the key.
        assert_eq!(
            key(wgt::InstanceFlags::empty()),
            key(wgt::InstanceFlags::VALIDATION)
        );

        let none = wgt::Features::empty();
        let dxc = |debug_info, features| {
            validation_key(
                &dxc_identity(
                    &dxc_version(1, 8, 4823, b"416fab6b5"),
                    &dxc_device_args_of(debug_info, features),
                )
                .unwrap(),
                "6_0",
            )
        };
        assert_ne!(dxc(false, none), dxc(true, none));
        assert_ne!(
            dxc(false, none),
            validation_key(
                &dxc_identity(&dxc_version(1, 7, 4823, b"416fab6b5"), &[]).unwrap(),
                "6_0"
            )
        );
    }

    fn dxc_version(major: u32, minor: u32, commit_count: u32, commit_hash: &[u8]) -> DxcVersion {
        DxcVersion {
            major,
            minor,
            build: Some(DxcBuild::Commit {
                count: commit_count,
                hash: commit_hash.to_vec(),
            }),
        }
    }

    #[test]
    fn the_validation_key_follows_each_feature_that_turns_on_16_bit_types() {
        let key = |features| {
            validation_key(
                &dxc_identity(
                    &dxc_version(1, 8, 4823, b"416fab6b5"),
                    &dxc_device_args_of(false, features),
                )
                .unwrap(),
                "6_0",
            )
        };
        let none = key(wgt::Features::empty());
        assert_ne!(none, key(wgt::Features::SHADER_F16));
        assert_ne!(none, key(wgt::Features::SHADER_I16));
    }

    #[test]
    fn the_validation_key_follows_dxc_s_version_string_within_one_minor_version() {
        let key = |string: &[u8]| {
            let version = DxcVersion {
                major: 1,
                minor: 7,
                build: Some(DxcBuild::VersionString(string.to_vec())),
            };
            validation_key(&dxc_identity(&version, &[]).unwrap(), "6_0")
        };
        assert_ne!(key(b"1.7.2308.0"), key(b"1.7.2212.0"));
    }

    #[test]
    fn the_validation_key_follows_dxc_s_commit_within_one_minor_version() {
        let key = |commit_count, commit_hash| {
            validation_key(
                &dxc_identity(&dxc_version(1, 8, commit_count, commit_hash), &[]).unwrap(),
                "6_0",
            )
        };
        assert_ne!(key(4823, &b"416fab6b5"[..]), key(4891, &b"af14220b4"[..]));
    }

    #[test]
    fn a_dxc_that_names_no_build_has_no_identity() {
        let version = DxcVersion {
            major: 1,
            minor: 8,
            build: None,
        };
        assert_eq!(dxc_identity(&version, &[]), None);
    }
}

#[cfg(test)]
mod tests {
    use super::sanitize_source_name;

    #[test]
    fn sanitize_source_name_anchors_to_current_dir() {
        assert_eq!(sanitize_source_name("shader").as_deref(), Some("./shader"));
        assert_eq!(
            sanitize_source_name("shader with spaces").as_deref(),
            Some("./shader with spaces")
        );
    }

    #[test]
    fn sanitize_source_name_replaces_path_syntax() {
        assert_eq!(
            sanitize_source_name("Renderer::shader").as_deref(),
            Some("./Renderer--shader")
        );
        assert_eq!(
            sanitize_source_name("renderer/shader").as_deref(),
            Some("./renderer-shader")
        );
        assert_eq!(
            sanitize_source_name("renderer\\shader").as_deref(),
            Some("./renderer-shader")
        );
        assert_eq!(
            sanitize_source_name("C:/shader").as_deref(),
            Some("./C--shader")
        );
    }

    #[test]
    fn sanitize_source_name_defuses_command_line_flags() {
        assert_eq!(sanitize_source_name("-foo").as_deref(), Some("./-foo"));
        assert_eq!(sanitize_source_name("/foo").as_deref(), Some("./-foo"));
    }

    #[test]
    fn sanitize_source_name_replaces_control_chars() {
        assert_eq!(
            sanitize_source_name("shader\twith\ttabs").as_deref(),
            Some("./shader-with-tabs")
        );
        assert_eq!(sanitize_source_name("a\nb").as_deref(), Some("./a-b"));
        assert_eq!(sanitize_source_name("a\u{7}b").as_deref(), Some("./a-b"));
    }

    #[test]
    fn sanitize_source_name_drops_empty() {
        assert_eq!(sanitize_source_name(""), None);
    }
}
