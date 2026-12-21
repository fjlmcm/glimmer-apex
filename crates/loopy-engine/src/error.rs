use loopy_core::CoreError;
use loopy_gguf::GgufError;
#[cfg(target_os = "macos")]
use loopy_metal::MetalError;
#[cfg(not(target_os = "macos"))]
use loopy_cuda::CudaError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("gguf error: {0}")]
    Gguf(#[from] GgufError),

    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[cfg(target_os = "macos")]
    #[error("metal error: {0}")]
    Metal(#[from] MetalError),

    #[cfg(not(target_os = "macos"))]
    #[error("cuda error: {0}")]
    Cuda(#[from] CudaError),

    #[error("invalid engine configuration: {0}")]
    InvalidConfig(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("missing or incompatible tensor '{name}': {reason}")]
    TensorError { name: String, reason: String },

    #[error("unsupported model variant or operation: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, EngineError>;
