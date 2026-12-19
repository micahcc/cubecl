//! Register native kernels produced outside the runtime.

use cubecl_core::prelude::KernelId;
use cubecl_server::kernel::{BufferIOAttr, CubeKernel};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

/// A HIP code object with the launch metadata for one kernel specialization.
#[derive(Clone, Debug)]
pub struct NativeImage {
    pub binary: Vec<u8>,
    pub entrypoint_name: String,
    pub shared_mem_bytes: usize,
    pub io: Option<Vec<BufferIOAttr>>,
}

type Registry = HashMap<(KernelId, String), NativeImage>;
static IMAGES: OnceLock<RwLock<Registry>> = OnceLock::new();

impl NativeImage {
    /// Register for the given HIP architecture name before the first launch.
    /// Already loaded modules are unaffected. Other targets use normal compilation.
    ///
    /// # Safety
    /// The caller must trust the machine code and ensure the target, entry point,
    /// argument ABI, buffer access modes and shared memory match this specialization.
    pub unsafe fn register(self, kernel: &dyn CubeKernel, target: String) {
        IMAGES
            .get_or_init(Default::default)
            .write()
            .unwrap()
            .insert((kernel.id(), target), self);
    }
}

pub(crate) fn lookup(id: &KernelId, target: String) -> Option<NativeImage> {
    IMAGES
        .get()?
        .read()
        .unwrap()
        .get(&(id.clone(), target))
        .cloned()
}
