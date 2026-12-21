use thiserror::Error;

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("cuda device error ({code}): {message}")]
    Runtime { code: i32, message: String },

    #[error("no CUDA device available")]
    DeviceNotFound,

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("unsupported operation or quant type: {0}")]
    Unsupported(String),

    #[error("buffer overflow or out-of-bounds offset: {0}")]
    OutOfBounds(String),

    #[error("gguf error: {0}")]
    Gguf(#[from] loopy_gguf::GgufError),
}

pub type Result<T> = std::result::Result<T, CudaError>;
