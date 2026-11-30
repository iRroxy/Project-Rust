use ai_core::DEFAULT_RRF_K;
use ai_eval::{CorpusIndex, EvalDataset, EvalStrategy, run_evaluation};
use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "rag-eval",
    version,
    about = "Offline RAG retrieval evaluator and golden dataset CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum OutputFormat {
    Markdown,
    Json,
}

#[derive(Subcommand)]
enum Commands {
    /// Validate a golden evaluation dataset (.json or .jsonl).
    Validate {
        #[arg(long)]
        dataset: PathBuf,
    },
    /// Print the JSON Schema for EvalCase records.
    Schema,
    /// Run offline retrieval evaluation across selected strategies.
    Run {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long = "corpus", required = true)]
        corpus: Vec<PathBuf>,
        #[arg(
            long,
            value_delimiter = ',',
            default_values_t = [
                EvalStrategy::Vector,
                EvalStrategy::Keyword,
                EvalStrategy::Hybrid,
                EvalStrategy::HybridRerank
            ]
        )]
        strategies: Vec<EvalStrategy>,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        #[arg(long, default_value_t = DEFAULT_RRF_K)]
        rrf_k: usize,
        #[arg(long, value_enum, default_value_t = OutputFormat::Markdown)]
        format: OutputFormat,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Validate { dataset } => {
            let loaded = EvalDataset::load_from_path(&dataset)?;
            println!(
                "Validated {} evaluation cases in {}",
                loaded.cases.len(),
                dataset.display()
            );
        }
        Commands::Schema => {
            println!(
                "{}",
                serde_json::to_string_pretty(&EvalDataset::json_schema())?
            );
        }
        Commands::Run {
            dataset,
            corpus,
            strategies,
            top_k,
            rrf_k,
            format,
            output,
        } => {
            let loaded = EvalDataset::load_from_path(&dataset)?;
            let index = CorpusIndex::build_from_paths(&corpus).await?;
            let report =
                run_evaluation(&index, &loaded, &dataset, &strategies, top_k, rrf_k).await?;

            let rendered = match format {
                OutputFormat::Markdown => report.render_markdown(),
                OutputFormat::Json => report.render_json()?,
            };

            if let Some(path) = output {
                if let Some(parent) = path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&path, &rendered)?;
                println!("Wrote evaluation report to {}", path.display());
            } else {
                println!("{rendered}");
            }
        }
    }

    Ok(())
}
