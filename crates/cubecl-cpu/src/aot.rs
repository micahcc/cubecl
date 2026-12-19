//! Register host object files compiled with `CubeCL`'s CPU ABI.

use cubecl_server::compiler::ImageRegistry;
use cubecl_server::kernel::{BufferIOAttr, CubeKernel};
use std::sync::{Arc, OnceLock};

pub use cubecl_llvm::KernelRequirements;

/// An LLVM object and its launch requirements, before linking into the host process.
pub struct NativeImage {
    pub binary: Vec<u8>,
    pub entrypoint_name: String,
    pub requirements: KernelRequirements,
    pub io: Vec<BufferIOAttr>,
}

pub(crate) static IMAGES: ImageRegistry<(String, u32), Arc<NativeImage>> = ImageRegistry::new();

impl NativeImage {
    /// Record this on the build host for objects compiled with LLVM's native target.
    pub fn host_target() -> &'static str {
        static HOST: OnceLock<String> = OnceLock::new();
        HOST.get_or_init(|| {
            let (cpu, features) = cubecl_llvm::host_cpu_target();
            format!(
                "{}-{}-{cpu}-{features}",
                std::env::consts::ARCH,
                std::env::consts::OS
            )
        })
    }

    /// Install for a specific host target and exact buffer alignment in bytes.
    ///
    /// # Safety
    /// The object must be trusted and compiled for this kernel, platform ABI, CPU
    /// features, alignment, buffer access modes and launch requirements.
    pub unsafe fn register(self, kernel: &dyn CubeKernel, target: String, alignment: u32) {
        assert!(alignment.is_power_of_two());
        IMAGES.insert(kernel.id(), (target, alignment), Arc::new(self));
    }
}
