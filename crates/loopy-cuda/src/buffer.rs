use std::sync::Arc;

use crate::device::{CudaDevice, CudaStream};
use crate::error::{CudaError, Result};
use crate::ffi;

pub struct PinnedHostBuffer {
    ptr: u64,
    len: usize,
}

unsafe impl Send for PinnedHostBuffer {}
unsafe impl Sync for PinnedHostBuffer {}

impl PinnedHostBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(16);
        let mut ptr = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_malloc_host(alloc_bytes as u64, &mut ptr) })?;
        Ok(Self {
            ptr,
            len: alloc_bytes,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as usize as *const u8, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as usize as *mut u8, self.len) }
    }

    #[inline]
    pub fn raw_ptr(&self) -> *const libc::c_void {
        self.ptr as usize as *const libc::c_void
    }

    #[inline]
    pub fn raw_mut_ptr(&mut self) -> *mut libc::c_void {
        self.ptr as usize as *mut libc::c_void
    }

    pub fn write_pod<T: Copy>(&mut self, slice: &[T]) -> Result<usize> {
        let bytes = std::mem::size_of_val(slice);
        if bytes > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "pinned write {bytes} bytes exceeds buffer {}",
                self.len
            )));
        }
        if bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    slice.as_ptr() as *const u8,
                    self.ptr as usize as *mut u8,
                    bytes,
                );
            }
        }
        Ok(bytes)
    }

    pub fn read_pod<T: Copy + Default>(&self) -> Result<T> {
        let bytes = std::mem::size_of::<T>();
        if bytes > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "pinned read {bytes} bytes exceeds buffer {}",
                self.len
            )));
        }
        let mut val = T::default();
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.ptr as usize as *const u8,
                &mut val as *mut T as *mut u8,
                bytes,
            );
        }
        Ok(val)
    }

    pub fn read_pod_vec<T: Copy + Default>(&self, count: usize) -> Result<Vec<T>> {
        let bytes = count.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            CudaError::OutOfBounds(format!("pinned read overflow count={count}"))
        })?;
        if bytes > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "pinned read {bytes} bytes exceeds buffer {}",
                self.len
            )));
        }
        let mut out = vec![T::default(); count];
        if bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.ptr as usize as *const u8,
                    out.as_mut_ptr() as *mut u8,
                    bytes,
                );
            }
        }
        Ok(out)
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = ffi::loopy_cuda_free_host(self.ptr);
            }
        }
    }
}

pub struct CudaBuffer {
    device: CudaDevice,
    dev_ptr: u64,
    len: usize,
    alloc_bytes: usize,
}

unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

impl CudaBuffer {
    pub fn alloc_uninit(device: CudaDevice, bytes: usize) -> Result<Arc<Self>> {
        let alloc_bytes = bytes.max(16).next_multiple_of(16);
        let mut dev_ptr = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_malloc(alloc_bytes as u64, &mut dev_ptr) })?;
        device.add_allocated(alloc_bytes as u64);
        Ok(Arc::new(Self {
            device,
            dev_ptr,
            len: bytes,
            alloc_bytes,
        }))
    }

    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn full_view(self: &Arc<Self>) -> CudaBufferView {
        CudaBufferView {
            buffer: Arc::clone(self),
            offset: 0,
            len: self.len,
        }
    }

    pub fn view(self: &Arc<Self>, offset: usize, len: usize) -> Result<CudaBufferView> {
        let end = offset.checked_add(len).ok_or_else(|| {
            CudaError::OutOfBounds(format!("buffer view overflow {offset} + {len}"))
        })?;
        if end > self.alloc_bytes {
            return Err(CudaError::OutOfBounds(format!(
                "buffer view {offset}..{end} exceeds allocated {}",
                self.alloc_bytes
            )));
        }
        Ok(CudaBufferView {
            buffer: Arc::clone(self),
            offset,
            len,
        })
    }

    pub fn zero_async(&self, stream: &CudaStream) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_memset_async(self.dev_ptr, 0, self.alloc_bytes as u64, stream.raw())
        })
    }

    pub fn copy_d2d_async(
        &self,
        dst_offset: usize,
        src_dev_ptr: u64,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let end = dst_offset.checked_add(bytes).ok_or_else(|| {
            CudaError::OutOfBounds(format!("d2d overflow {dst_offset} + {bytes}"))
        })?;
        if end > self.alloc_bytes {
            return Err(CudaError::OutOfBounds(format!(
                "d2d copy {dst_offset}..{end} exceeds allocated {}",
                self.alloc_bytes
            )));
        }
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_memcpy_d2d(
                self.dev_ptr + dst_offset as u64,
                src_dev_ptr,
                bytes as u64,
                stream.raw(),
            )
        })
    }

    pub fn upload_async(&self, stream: &CudaStream, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if data.len() > self.alloc_bytes {
            return Err(CudaError::OutOfBounds(format!(
                "upload {} bytes exceeds buffer {}",
                data.len(),
                self.alloc_bytes
            )));
        }
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_memcpy_h2d(
                self.dev_ptr,
                data.as_ptr() as *const libc::c_void,
                data.len() as u64,
                stream.raw(),
            )
        })
    }

    pub fn upload_sync(&self, stream: &CudaStream, data: &[u8]) -> Result<()> {
        self.upload_async(stream, data)?;
        stream.synchronize()
    }

    pub fn download_sync(&self, stream: &CudaStream, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        if dst.len() > self.alloc_bytes {
            return Err(CudaError::OutOfBounds(format!(
                "download {} bytes exceeds buffer {}",
                dst.len(),
                self.alloc_bytes
            )));
        }
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_memcpy_d2h(
                dst.as_mut_ptr() as *mut libc::c_void,
                self.dev_ptr,
                dst.len() as u64,
                stream.raw(),
            )
        })?;
        stream.synchronize()
    }

    pub fn upload_pod_async<T: Copy>(&self, stream: &CudaStream, slice: &[T]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
        };
        self.upload_async(stream, bytes)
    }

    pub fn upload_from_pinned_async(
        &self,
        stream: &CudaStream,
        pinned: &PinnedHostBuffer,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if bytes > self.alloc_bytes || bytes > pinned.len() {
            return Err(CudaError::OutOfBounds(format!(
                "pinned H2D {bytes} bytes exceeds dev={} or host={}",
                self.alloc_bytes,
                pinned.len()
            )));
        }
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_memcpy_h2d(self.dev_ptr, pinned.raw_ptr(), bytes as u64, stream.raw())
        })
    }

    pub fn download_to_pinned_async(
        &self,
        stream: &CudaStream,
        pinned: &mut PinnedHostBuffer,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if bytes > self.alloc_bytes || bytes > pinned.len() {
            return Err(CudaError::OutOfBounds(format!(
                "pinned D2H {bytes} bytes exceeds dev={} or host={}",
                self.alloc_bytes,
                pinned.len()
            )));
        }
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_memcpy_d2h(
                pinned.raw_mut_ptr(),
                self.dev_ptr,
                bytes as u64,
                stream.raw(),
            )
        })
    }

    pub fn read_f32(&self, stream: &CudaStream, count: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; count];
        let dst = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, count * 4)
        };
        self.download_sync(stream, dst)?;
        Ok(out)
    }

    pub fn read_u32(&self, stream: &CudaStream, count: usize) -> Result<Vec<u32>> {
        let mut out = vec![0u32; count];
        let dst = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, count * 4)
        };
        self.download_sync(stream, dst)?;
        Ok(out)
    }

    pub fn read_pod<T: Copy + Default>(&self, stream: &CudaStream) -> Result<T> {
        let mut val = T::default();
        let dst = unsafe {
            std::slice::from_raw_parts_mut(&mut val as *mut T as *mut u8, std::mem::size_of::<T>())
        };
        self.download_sync(stream, dst)?;
        Ok(val)
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.dev_ptr != 0 {
            unsafe {
                let _ = ffi::loopy_cuda_free(self.dev_ptr);
            }
            self.device.sub_allocated(self.alloc_bytes as u64);
        }
    }
}

#[derive(Clone)]
pub struct CudaBufferView {
    pub buffer: Arc<CudaBuffer>,
    pub offset: usize,
    pub len: usize,
}

impl std::fmt::Debug for CudaBufferView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaBufferView")
            .field("dev_ptr", &self.dev_ptr())
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}

impl CudaBufferView {
    #[inline]
    pub fn dev_ptr(&self) -> u64 {
        self.buffer.dev_ptr() + self.offset as u64
    }

    pub fn zero_async(&self, stream: &CudaStream) -> Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_memset_async(self.dev_ptr(), 0, self.len as u64, stream.raw())
        })
    }

    pub fn copy_d2d_async(
        &self,
        dst_offset: usize,
        src_dev_ptr: u64,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let end = dst_offset.checked_add(bytes).ok_or_else(|| {
            CudaError::OutOfBounds(format!("view d2d overflow {dst_offset} + {bytes}"))
        })?;
        if end > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "view d2d copy {dst_offset}..{end} exceeds view len {}",
                self.len
            )));
        }
        self.buffer
            .copy_d2d_async(self.offset + dst_offset, src_dev_ptr, bytes, stream)
    }

    pub fn slice(&self, rel_off: usize, len: usize) -> Result<Self> {
        let end = rel_off.checked_add(len).ok_or_else(|| {
            CudaError::OutOfBounds(format!("view slice overflow {rel_off} + {len}"))
        })?;
        if end > self.len {
            return Err(CudaError::OutOfBounds(format!(
                "view slice {rel_off}..{end} exceeds view len {}",
                self.len
            )));
        }
        Ok(Self {
            buffer: Arc::clone(&self.buffer),
            offset: self.offset + rel_off,
            len,
        })
    }
}

/// Page-locked, device-mapped alias of existing read-only host memory, such as a table inside
/// an mmap'd GGUF file. Pinning keeps the pages resident and lets kernels read them zero-copy.
pub struct HostRegistration {
    ptr: usize,
    dev_ptr: u64,
    len: usize,
}

unsafe impl Send for HostRegistration {}
unsafe impl Sync for HostRegistration {}

impl HostRegistration {
    /// Registers `[ptr, ptr + len)` read-only.
    ///
    /// # Safety
    /// The memory must stay mapped and unmodified until this value is dropped.
    pub unsafe fn register_readonly(ptr: *const u8, len: usize) -> Result<Self> {
        let mut dev_ptr = 0u64;
        ffi::check_cuda(ffi::loopy_cuda_host_register_readonly(
            ptr as *const libc::c_void,
            len as u64,
            &mut dev_ptr,
        ))?;
        Ok(Self {
            ptr: ptr as usize,
            dev_ptr,
            len,
        })
    }

    /// Device address aliasing the first registered byte.
    pub fn dev_ptr(&self) -> u64 {
        self.dev_ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for HostRegistration {
    fn drop(&mut self) {
        unsafe {
            let _ = ffi::loopy_cuda_host_unregister(self.ptr as *const libc::c_void);
        }
    }
}
