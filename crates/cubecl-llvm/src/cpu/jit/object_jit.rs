//! ORC ownership for a trusted, externally compiled host object.
use llvm_sys::core::LLVMCreateMemoryBufferWithMemoryRangeCopy;
use llvm_sys::error::{LLVMDisposeErrorMessage, LLVMErrorRef, LLVMGetErrorMessage};
use llvm_sys::orc2::lljit::{
    LLVMOrcCreateLLJIT, LLVMOrcDisposeLLJIT, LLVMOrcLLJITAddObjectFile,
    LLVMOrcLLJITGetMainJITDylib, LLVMOrcLLJITLookup, LLVMOrcLLJITRef,
};
use std::ffi::{CStr, CString};

pub(crate) struct ObjectJit(LLVMOrcLLJITRef);

fn check(error: LLVMErrorRef) -> Result<(), String> {
    if error.is_null() {
        return Ok(());
    }
    // SAFETY: LLVMGetErrorMessage consumes the owned error and returns an owned C string.
    unsafe {
        let message = LLVMGetErrorMessage(error);
        let reason = CStr::from_ptr(message).to_string_lossy().into_owned();
        LLVMDisposeErrorMessage(message);
        Err(reason)
    }
}

impl ObjectJit {
    /// # Safety
    /// The caller must trust the object and retain the JIT for the symbol's lifetime.
    pub(crate) unsafe fn load(bytes: &[u8], entry: &str) -> Result<(Self, u64), String> {
        let name = CString::new(entry).map_err(|e| e.to_string())?;
        let mut raw = std::ptr::null_mut();
        let mut address = 0;
        // SAFETY: LLVM owns the copied object buffer after AddObjectFile, even on failure.
        unsafe {
            check(LLVMOrcCreateLLJIT(&mut raw, std::ptr::null_mut()))?;
            let owner = Self(raw);
            let buffer = LLVMCreateMemoryBufferWithMemoryRangeCopy(
                bytes.as_ptr().cast(),
                bytes.len(),
                name.as_ptr(),
            );
            check(LLVMOrcLLJITAddObjectFile(
                raw,
                LLVMOrcLLJITGetMainJITDylib(raw),
                buffer,
            ))?;
            check(LLVMOrcLLJITLookup(raw, &mut address, name.as_ptr()))?;
            if address == 0 {
                return Err("null kernel entry point".into());
            }
            Ok((owner, address))
        }
    }
}

impl Drop for ObjectJit {
    fn drop(&mut self) {
        // SAFETY: this is the only owner and no kernel can still be executing.
        let _ = check(unsafe { LLVMOrcDisposeLLJIT(self.0) });
    }
}
