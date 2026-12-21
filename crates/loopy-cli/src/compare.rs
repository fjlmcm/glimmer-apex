use std::path::{Path, PathBuf};
use std::process::Command;

use clap::Args;

/// Run or display side-by-side comparison benchmarks against llama.cpp.
#[derive(Debug, Args)]
pub struct CompareArgs {
    /// Path to compare.py (auto-detected under bench/compare.py if omitted).
    #[arg(long)]
    pub script: Option<PathBuf>,

    /// Path to comparison results file (comparison.md or comparison.json) when using --cached.
    #[arg(long)]
    pub results: Option<PathBuf>,

    /// Display previously recorded comparison results without running benchmarks.
    #[arg(long)]
    pub cached: bool,

    /// Extra arguments forwarded directly to bench/compare.py.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub passthrough: Vec<String>,
}

fn find_repo_file(relative: &str) -> Option<PathBuf> {
    let mut dir = std::env::current_dir().ok()?;
    loop {
        let candidate = dir.join(relative);
        if candidate.exists() {
            return Some(candidate);
        }
        if !dir.pop() {
            break;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent()?.to_path_buf();
        loop {
            let candidate = dir.join(relative);
            if candidate.exists() {
                return Some(candidate);
            }
            if !dir.pop() {
                break;
            }
        }
    }
    None
}

fn display_cached_results(path: &Path) -> anyhow::Result<()> {
    let contents = std::fs::read_to_string(path)?;
    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        let val: serde_json::Value = serde_json::from_str(&contents)?;
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        print!("{contents}");
    }
    Ok(())
}

pub fn execute(args: CompareArgs) -> anyhow::Result<()> {
    if args.cached {
        let results_path = match args.results {
            Some(p) => p,
            None => find_repo_file("bench/results/comparison.md")
                .or_else(|| find_repo_file("bench/results/comparison.json"))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "No cached results found at bench/results/comparison.md or comparison.json"
                    )
                })?,
        };
        return display_cached_results(&results_path);
    }

    let script_path = match args.script {
        Some(p) => p,
        None => find_repo_file("bench/compare.py").ok_or_else(|| {
            anyhow::anyhow!("Could not find bench/compare.py from current directory")
        })?,
    };

    if !script_path.exists() {
        anyhow::bail!("Comparison script not found: {}", script_path.display());
    }

    let repo_root = script_path
        .parent()
        .and_then(|p| p.parent())
        .unwrap_or_else(|| Path::new("."));

    let status = Command::new("python3")
        .arg(&script_path)
        .args(&args.passthrough)
        .current_dir(repo_root)
        .status()?;

    if !status.success() {
        anyhow::bail!("compare.py exited with status {status}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Wrapper {
        #[command(flatten)]
        args: CompareArgs,
    }

    #[test]
    fn forwards_compare_flags() {
        let w = Wrapper::try_parse_from([
            "compare",
            "--model",
            "m.gguf",
            "--assistant",
            "a.gguf",
            "--rounds",
            "5",
            "--spec",
            "off",
            "mtp",
        ])
        .unwrap();
        assert!(!w.args.cached);
        assert_eq!(
            w.args.passthrough,
            vec!["--model", "m.gguf", "--assistant", "a.gguf", "--rounds", "5", "--spec", "off", "mtp"]
        );
    }
}
