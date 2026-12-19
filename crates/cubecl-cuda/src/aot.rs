//! Offline compilation and registration of native Cuda kernels.
//!
//! Serialize a compiled image at build time, embed it in the application and
//! register it against the same specialization before its first launch.
//! The build and application must use the same CubeCL revision and launch ABI.

use crate::compiler::{CudaBackend, CudaCompilationOptions, CudaCompiler, CudaRepresentation};
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct CudaArtifact {
    pub entrypoint_name: String,
    pub shared_mem_bytes: usize,
    pub io: Option<Vec<cubecl_server::kernel::BufferIOAttr>>,
    pub binary: Vec<u8>,
}
use cubecl_core::prelude::KernelId;
use cubecl_environment::backtrace::BackTrace;
use cubecl_server::compiler::CompilationError;
use cubecl_server::kernel::{CompiledKernel, CubeKernel, define_kernel};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

/// A native image, its device target and the metadata needed by the launcher.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct KernelImage {
    target: u32,
    artifact: CudaArtifact,
}

type Registry = HashMap<(KernelId, u32), CudaArtifact>;
static IMAGES: OnceLock<RwLock<Registry>> = OnceLock::new();

pub(crate) fn lookup(id: &KernelId, target: u32) -> Option<CudaArtifact> {
    IMAGES
        .get()?
        .read()
        .unwrap()
        .get(&(id.clone(), target))
        .cloned()
}

fn error(reason: impl ToString) -> CompilationError {
    CompilationError::Generic {
        reason: reason.to_string(),
        backtrace: BackTrace::capture(),
    }
}

impl KernelImage {
    /// Lower a CubeCL kernel with LLVM without initializing a GPU.
    /// Pass the CUDA compute capability (80 for SM80). Requires ptxas on PATH.
    pub fn compile(kernel: &dyn CubeKernel, target: u32) -> Result<Self, CompilationError> {
        let arch = cubecl_core::ir::nvidia::SmArch::new(target, true);
        let mut options = CudaCompilationOptions {
            arch: Some(arch),
            ..Default::default()
        };
        options.cpp.supports_features.grid_constants = target >= 70;
        let compiled = CompiledKernel::compile(
            kernel,
            define_kernel(kernel)?,
            &mut CudaCompiler::new(CudaBackend::Llvm),
            &options,
        )?;
        let Some(CudaRepresentation::Llvm(module)) = compiled.repr else {
            return Err(error("offline compilation requires a CubeCL IR kernel"));
        };
        let dir = tempfile::tempdir().map_err(error)?;
        let source = dir.path().join("kernel.ptx");
        let binary = dir.path().join("kernel.cubin");
        let ptx = std::ffi::CStr::from_bytes_with_nul(
            // SAFETY: c_char is a byte, and the view only borrows the live PTX.
            unsafe {
                std::slice::from_raw_parts(module.ptx.as_ptr().cast::<u8>(), module.ptx.len())
            },
        )
        .map_err(error)?;
        std::fs::write(&source, ptx.to_bytes()).map_err(error)?;
        let output = std::process::Command::new("ptxas")
            .arg("-v")
            .arg(format!("-arch={}", arch.target_cpu()))
            .arg(&source)
            .arg("-o")
            .arg(&binary)
            .output()
            .map_err(error)?;
        let assembler_log = String::from_utf8_lossy(&output.stderr).into_owned();
        if !output.status.success() {
            return Err(error(format!("ptxas {}: {assembler_log}", output.status)));
        }
        let cubin = std::fs::read(binary).map_err(error)?;
        Ok(Self {
            target,
            artifact: CudaArtifact {
                entrypoint_name: compiled.entrypoint_name,
                shared_mem_bytes: module.shared_memory_size,
                io: compiled.io,
                binary: cubin,
            },
        })
    }

    /// Register before the first launch. Other targets and specializations
    /// continue through the normal compiler.
    ///
    /// # Safety
    /// This must be trusted output of [Self::compile] for exactly this kernel,
    /// including its source, argument layout, device capabilities and settings.
    pub unsafe fn register(self, kernel: &dyn CubeKernel) {
        IMAGES
            .get_or_init(Default::default)
            .write()
            .unwrap()
            .insert((kernel.id(), self.target), self.artifact);
    }
}
