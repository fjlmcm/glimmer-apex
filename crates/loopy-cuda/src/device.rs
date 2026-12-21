use std::ffi::CStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::buffer::{CudaBuffer, PinnedHostBuffer};
use crate::error::{CudaError, Result};
use crate::ffi;

#[derive(Clone, Debug)]
pub struct CudaDeviceInfo {
    pub device_id: i32,
    pub major: i32,
    pub minor: i32,
    pub sm_count: i32,
    pub memory_clock_khz: i32,
    pub memory_bus_width_bits: i32,
    pub total_global_mem_bytes: usize,
    pub l2_cache_bytes: usize,
    pub name: String,
}

pub struct CudaStream {
    handle: u64,
}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut handle = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_stream_create(&mut handle) })?;
        Ok(Self { handle })
    }

    #[inline]
    pub fn raw(&self) -> u64 {
        self.handle
    }

    pub fn synchronize(&self) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_stream_synchronize(self.handle) })
    }

    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_stream_wait_event(self.handle, event.raw()) })
    }

    pub fn set_l2_persist(&self, base_ptr: u64, num_bytes: u64, hit_ratio: f32) -> Result<()> {
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_stream_set_l2_persist(self.handle, base_ptr, num_bytes, hit_ratio)
        })
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                let _ = ffi::loopy_cuda_stream_destroy(self.handle);
            }
        }
    }
}

pub struct CudaEvent {
    handle: u64,
}

impl CudaEvent {
    pub fn new() -> Result<Self> {
        let mut handle = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_event_create(&mut handle) })?;
        Ok(Self { handle })
    }

    #[inline]
    pub fn raw(&self) -> u64 {
        self.handle
    }

    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_event_record(self.handle, stream.raw()) })
    }

    /// Blocks the host until all work captured by the last `record` has finished.
    pub fn synchronize(&self) -> Result<()> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_event_synchronize(self.handle) })
    }

    pub fn elapsed_ms(start: &CudaEvent, end: &CudaEvent) -> Result<f64> {
        let mut ms = 0.0f32;
        ffi::check_cuda(unsafe {
            ffi::loopy_cuda_event_elapsed_ms(start.raw(), end.raw(), &mut ms)
        })?;
        Ok(ms as f64)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                let _ = ffi::loopy_cuda_event_destroy(self.handle);
            }
        }
    }
}

struct CudaDeviceInner {
    info: CudaDeviceInfo,
    stream: CudaStream,
    allocated_bytes: AtomicU64,
    staging: Mutex<Option<PinnedHostBuffer>>,
}

#[derive(Clone)]
pub struct CudaDevice {
    inner: Arc<CudaDeviceInner>,
}

impl CudaDevice {
    pub fn system_default() -> Result<Self> {
        let mut count = 0i32;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_device_count(&mut count) })?;
        if count <= 0 {
            return Err(CudaError::DeviceNotFound);
        }
        let dev_id = std::env::var("LOOPY_CUDA_DEVICE")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .filter(|&id| id >= 0 && id < count)
            .unwrap_or(0);
        Self::new(dev_id)
    }

    pub fn new(device_id: i32) -> Result<Self> {
        ffi::check_cuda(unsafe { ffi::loopy_cuda_set_device(device_id) })?;
        let mut raw = ffi::LoopyCudaDeviceInfo::default();
        ffi::check_cuda(unsafe { ffi::loopy_cuda_device_info(device_id, &mut raw) })?;
        let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let info = CudaDeviceInfo {
            device_id: raw.device_id,
            major: raw.major,
            minor: raw.minor,
            sm_count: raw.sm_count,
            memory_clock_khz: raw.memory_clock_khz,
            memory_bus_width_bits: raw.memory_bus_width_bits,
            total_global_mem_bytes: raw.total_global_mem_bytes as usize,
            l2_cache_bytes: raw.l2_cache_bytes as usize,
            name,
        };
        let stream = CudaStream::new()?;
        Ok(Self {
            inner: Arc::new(CudaDeviceInner {
                info,
                stream,
                allocated_bytes: AtomicU64::new(0),
                staging: Mutex::new(None),
            }),
        })
    }

    pub fn info(&self) -> &CudaDeviceInfo {
        &self.inner.info
    }

    pub fn default_stream(&self) -> &CudaStream {
        &self.inner.stream
    }

    pub fn set_l2_persist_limit(&self, bytes: u64) -> Result<u64> {
        let mut applied = 0u64;
        ffi::check_cuda(unsafe { ffi::loopy_cuda_ctx_set_l2_persist_limit(bytes, &mut applied) })?;
        Ok(applied)
    }

    pub fn synchronize(&self) -> Result<()> {
        self.inner.stream.synchronize()
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.inner.allocated_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn add_allocated(&self, bytes: u64) {
        self.inner.allocated_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(crate) fn sub_allocated(&self, bytes: u64) {
        self.inner.allocated_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    pub fn alloc_uninit(&self, bytes: usize, _label: Option<&str>) -> Result<Arc<CudaBuffer>> {
        CudaBuffer::alloc_uninit(self.clone(), bytes)
    }

    pub fn alloc_zeroed(&self, bytes: usize, _label: Option<&str>) -> Result<Arc<CudaBuffer>> {
        let buf = CudaBuffer::alloc_uninit(self.clone(), bytes)?;
        buf.zero_async(&self.inner.stream)?;
        self.inner.stream.synchronize()?;
        Ok(buf)
    }

    pub fn alloc_shared_zeroed(&self, bytes: usize, label: Option<&str>) -> Result<Arc<CudaBuffer>> {
        self.alloc_zeroed(bytes, label)
    }

    pub fn alloc_shared_init(&self, data: &[u8], _label: Option<&str>) -> Result<Arc<CudaBuffer>> {
        let buf = CudaBuffer::alloc_uninit(self.clone(), data.len())?;
        if !data.is_empty() {
            buf.upload_sync(&self.inner.stream, data)?;
        }
        Ok(buf)
    }

    pub fn alloc_f32_init(&self, data: &[f32], label: Option<&str>) -> Result<Arc<CudaBuffer>> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.alloc_shared_init(bytes, label)
    }

    pub fn ensure_staging_upload(&self, dst: &CudaBuffer, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if data.len() <= 64 * 1024 * 1024 {
            let mut guard = self.inner.staging.lock().unwrap();
            let need_realloc = guard.as_ref().is_none_or(|b| b.len() < data.len());
            if need_realloc {
                *guard = Some(PinnedHostBuffer::alloc(data.len().next_power_of_two().max(4096))?);
            }
            let pinned = guard.as_mut().unwrap();
            pinned.as_mut_slice()[..data.len()].copy_from_slice(data);
            unsafe {
                ffi::check_cuda(ffi::loopy_cuda_memcpy_h2d(
                    dst.dev_ptr(),
                    pinned.as_slice().as_ptr() as *const libc::c_void,
                    data.len() as u64,
                    self.inner.stream.raw(),
                ))?;
            }
            self.inner.stream.synchronize()?;
            Ok(())
        } else {
            // Chunked pinned-staging upload for giant tensors (>64 MB).
            let chunk_cap = 64 * 1024 * 1024usize;
            let mut guard = self.inner.staging.lock().unwrap();
            let need_realloc = guard.as_ref().is_none_or(|b| b.len() < chunk_cap);
            if need_realloc {
                *guard = Some(PinnedHostBuffer::alloc(chunk_cap)?);
            }
            let pinned = guard.as_mut().unwrap();
            let mut off = 0usize;
            while off < data.len() {
                let take = (data.len() - off).min(chunk_cap);
                pinned.as_mut_slice()[..take].copy_from_slice(&data[off..off + take]);
                unsafe {
                    ffi::check_cuda(ffi::loopy_cuda_memcpy_h2d(
                        dst.dev_ptr() + off as u64,
                        pinned.as_slice().as_ptr() as *const libc::c_void,
                        take as u64,
                        self.inner.stream.raw(),
                    ))?;
                }
                self.inner.stream.synchronize()?;
                off += take;
            }
            Ok(())
        }
    }
}

/// Brackets a region for `nsys --capture-range=cudaProfilerApi`. No-op cost outside a profiler.
pub fn profiler_start() {
    unsafe {
        let _ = crate::ffi::loopy_cuda_profiler_start();
    }
}

pub fn profiler_stop() {
    unsafe {
        let _ = crate::ffi::loopy_cuda_profiler_stop();
    }
}
