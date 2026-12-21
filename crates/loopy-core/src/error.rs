use loopy_gguf::GgufError;

pub type Result<T> = std::result::Result<T, CoreError>;

#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] GgufError),

    #[error("unsupported architecture '{0}'")]
    UnsupportedArchitecture(String),

    #[error("invalid model configuration: {0}")]
    InvalidConfig(String),

    #[error("tensor '{name}' shape mismatch: expected {expected}, got {got:?}")]
    TensorShapeMismatch {
        name: String,
        expected: String,
        got: [u64; 4],
    },

    #[error("token id {token_id} out of vocabulary bounds (vocab_size={vocab_size})")]
    TokenOutOfRange { token_id: u32, vocab_size: usize },

    #[error("position {pos} out of KV cache bounds (len={len})")]
    PositionOutOfRange { pos: usize, len: usize },

    #[error("invalid runtime argument: {0}")]
    InvalidArgument(String),
}
