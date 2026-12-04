use crate::embedding::{EmbeddingError, EmbeddingProvider};
use futures_util::StreamExt;
use futures_util::stream::FuturesUnordered;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use tracing::{debug, warn};

/// Default number of texts packed into a single upstream embedding request.
pub const DEFAULT_EMBEDDING_BATCH_SIZE: usize = 16;
/// Default maximum number of concurrent upstream embedding requests.
pub const DEFAULT_EMBEDDING_MAX_CONCURRENCY: usize = 5;
/// Default retry attempts for transient upstream errors (429 / 5xx / network).
pub const DEFAULT_EMBEDDING_MAX_RETRIES: usize = 3;
/// Default base delay for exponential backoff retries.
pub const DEFAULT_EMBEDDING_INITIAL_BACKOFF: Duration = Duration::from_millis(200);
/// Default ceiling for exponential backoff (and `Retry-After`) waits.
pub const DEFAULT_EMBEDDING_MAX_BACKOFF: Duration = Duration::from_secs(10);

/// Configuration for [`BatchEmbeddingPipeline`].
#[derive(Debug, Clone)]
pub struct BatchEmbeddingConfig {
    /// Maximum texts per upstream `embed_batch` call (clamped to `>= 1`).
    pub batch_size: usize,
    /// Maximum concurrent in-flight upstream requests enforced via [`Semaphore`] (clamped to `>= 1`).
    pub max_concurrency: usize,
    /// Number of retries after an initial transient failure (`0` disables retries).
    pub max_retries: usize,
    /// Base delay for exponential backoff (`initial_backoff * 2^attempt`).
    pub initial_backoff: Duration,
    /// Upper bound for any single retry wait (including server `Retry-After` hints).
    pub max_backoff: Duration,
    /// Optional upfront vector dimensionality check (e.g. `Some(1536)` for `pgvector vector(1536)`).
    pub expected_dimensions: Option<usize>,
}

impl Default for BatchEmbeddingConfig {
    fn default() -> Self {
        Self {
            batch_size: DEFAULT_EMBEDDING_BATCH_SIZE,
            max_concurrency: DEFAULT_EMBEDDING_MAX_CONCURRENCY,
            max_retries: DEFAULT_EMBEDDING_MAX_RETRIES,
            initial_backoff: DEFAULT_EMBEDDING_INITIAL_BACKOFF,
            max_backoff: DEFAULT_EMBEDDING_MAX_BACKOFF,
            expected_dimensions: None,
        }
    }
}

impl BatchEmbeddingConfig {
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    pub fn with_max_concurrency(mut self, max_concurrency: usize) -> Self {
        self.max_concurrency = max_concurrency.max(1);
        self
    }

    pub fn with_max_retries(mut self, max_retries: usize) -> Self {
        self.max_retries = max_retries;
        self
    }

    pub fn with_backoff(mut self, initial: Duration, max: Duration) -> Self {
        self.initial_backoff = initial;
        self.max_backoff = max.max(initial);
        self
    }

    pub fn with_expected_dimensions(mut self, dimensions: usize) -> Self {
        self.expected_dimensions = Some(dimensions);
        self
    }
}

/// Execution telemetry returned alongside embedded vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingPipelineStats {
    pub total_items: usize,
    pub total_batches: usize,
    pub total_retries: usize,
    pub elapsed_ms: f64,
}

/// Rate-limited, concurrent batch embedding pipeline backed by [`tokio::sync::Semaphore`].
///
/// Splits large chunk collections into fixed-size batches, bounds concurrent upstream
/// requests with an `Arc<Semaphore>`, retries transient failures (429 / 5xx / network)
/// using exponential backoff with jitter *without* holding a semaphore permit during sleep,
/// and preserves exact input ordering.
#[derive(Clone)]
pub struct BatchEmbeddingPipeline {
    provider: Arc<dyn EmbeddingProvider>,
    semaphore: Arc<Semaphore>,
    config: BatchEmbeddingConfig,
}

impl std::fmt::Debug for BatchEmbeddingPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchEmbeddingPipeline")
            .field("provider", &self.provider.provider_name())
            .field("model", &self.provider.model_name())
            .field("dimensions", &self.provider.dimensions())
            .field("config", &self.config)
            .finish()
    }
}

impl BatchEmbeddingPipeline {
    /// Create a pipeline with the given provider and configuration.
    pub fn new(provider: Arc<dyn EmbeddingProvider>, mut config: BatchEmbeddingConfig) -> Self {
        config.batch_size = config.batch_size.max(1);
        config.max_concurrency = config.max_concurrency.max(1);
        if config.max_backoff < config.initial_backoff {
            config.max_backoff = config.initial_backoff;
        }
        let semaphore = Arc::new(Semaphore::new(config.max_concurrency));
        Self {
            provider,
            semaphore,
            config,
        }
    }

    /// Create a pipeline with [`BatchEmbeddingConfig::default`] (batch 16, concurrency 5, 3 retries).
    pub fn with_defaults(provider: Arc<dyn EmbeddingProvider>) -> Self {
        Self::new(provider, BatchEmbeddingConfig::default())
    }

    /// Underlying embedding provider.
    pub fn provider(&self) -> &Arc<dyn EmbeddingProvider> {
        &self.provider
    }

    /// Pipeline configuration.
    pub fn config(&self) -> &BatchEmbeddingConfig {
        &self.config
    }

    /// Embed a slice of texts in concurrent, rate-limited batches while preserving input order.
    pub async fn embed_texts(
        &self,
        texts: &[String],
    ) -> Result<(Vec<Vec<f32>>, EmbeddingPipelineStats), EmbeddingError> {
        self.embed_batches(texts.len(), |range| Cow::Borrowed(&texts[range]))
            .await
    }

    async fn embed_batches<'a>(
        &self,
        total_items: usize,
        make_batch: impl Fn(Range<usize>) -> Cow<'a, [String]>,
    ) -> Result<(Vec<Vec<f32>>, EmbeddingPipelineStats), EmbeddingError> {
        let started = Instant::now();

        if let Some(expected) = self.config.expected_dimensions {
            let actual = self.provider.dimensions();
            if actual != expected {
                return Err(EmbeddingError::DimensionMismatch {
                    index: 0,
                    expected,
                    actual,
                });
            }
        }

        if total_items == 0 {
            return Ok((
                Vec::new(),
                EmbeddingPipelineStats {
                    total_items: 0,
                    total_batches: 0,
                    total_retries: 0,
                    elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                },
            ));
        }

        let total_batches = total_items.div_ceil(self.config.batch_size);
        let retry_counter = AtomicUsize::new(0);

        debug!(
            provider = self.provider.provider_name(),
            model = self.provider.model_name(),
            total_items,
            total_batches,
            batch_size = self.config.batch_size,
            max_concurrency = self.config.max_concurrency,
            "Starting rate-limited batch embedding pipeline"
        );

        let run_batch = |batch_idx: usize| {
            let start = batch_idx * self.config.batch_size;
            let end = start
                .saturating_add(self.config.batch_size)
                .min(total_items);
            let texts = make_batch(start..end);
            let retries = &retry_counter;
            async move {
                let vectors = execute_batch_with_retry(
                    self.provider.as_ref(),
                    &self.semaphore,
                    batch_idx,
                    &texts,
                    &self.config,
                    retries,
                )
                .await?;
                Ok::<_, EmbeddingError>((batch_idx, vectors))
            }
        };
        let mut pending = 0..total_batches;
        let mut in_flight = FuturesUnordered::new();
        for batch_idx in pending.by_ref().take(self.config.max_concurrency) {
            in_flight.push(run_batch(batch_idx));
        }

        let mut ordered_batches = vec![Vec::new(); total_batches];
        while let Some(result) = in_flight.next().await {
            let (batch_idx, vectors) = result?;
            ordered_batches[batch_idx] = vectors;
            if let Some(next) = pending.next() {
                in_flight.push(run_batch(next));
            }
        }

        let mut embeddings = Vec::with_capacity(total_items);
        for batch in ordered_batches {
            embeddings.extend(batch);
        }

        if embeddings.len() != total_items {
            return Err(EmbeddingError::CountMismatch {
                expected: total_items,
                actual: embeddings.len(),
            });
        }

        let stats = EmbeddingPipelineStats {
            total_items,
            total_batches,
            total_retries: retry_counter.load(Ordering::Relaxed),
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        };

        debug!(
            total_items = stats.total_items,
            total_batches = stats.total_batches,
            total_retries = stats.total_retries,
            elapsed_ms = stats.elapsed_ms,
            "Completed batch embedding pipeline"
        );

        Ok((embeddings, stats))
    }

    /// Convenience helper to embed arbitrary domain items (e.g. `DocumentChunk`) while zipping
    /// each item back together with its corresponding vector in original order.
    pub async fn embed_items<T, F>(
        &self,
        items: Vec<T>,
        extract_text: F,
    ) -> Result<(Vec<(T, Vec<f32>)>, EmbeddingPipelineStats), EmbeddingError>
    where
        F: Fn(&T) -> &str,
    {
        let (vectors, stats) = self
            .embed_batches(items.len(), |range| {
                Cow::Owned(
                    items[range]
                        .iter()
                        .map(|item| extract_text(item).to_owned())
                        .collect(),
                )
            })
            .await?;
        let paired = items.into_iter().zip(vectors).collect();
        Ok((paired, stats))
    }
}

async fn execute_batch_with_retry(
    provider: &dyn EmbeddingProvider,
    semaphore: &Semaphore,
    batch_idx: usize,
    batch_texts: &[String],
    config: &BatchEmbeddingConfig,
    retry_counter: &AtomicUsize,
) -> Result<Vec<Vec<f32>>, EmbeddingError> {
    let mut attempt: usize = 0;

    loop {
        // Acquire semaphore permit only for the active network call, never across backoff sleeps.
        let permit = semaphore.acquire().await.map_err(|_| {
            EmbeddingError::InvalidResponse("embedding semaphore closed".to_string())
        })?;

        let result = provider.embed_batch(batch_texts).await;
        drop(permit);

        match result {
            Ok(vectors) => {
                if vectors.len() != batch_texts.len() {
                    return Err(EmbeddingError::CountMismatch {
                        expected: batch_texts.len(),
                        actual: vectors.len(),
                    });
                }
                return Ok(vectors);
            }
            Err(err) if err.is_retryable() && attempt < config.max_retries => {
                let delay = compute_backoff_delay(
                    attempt,
                    batch_idx,
                    config.initial_backoff,
                    config.max_backoff,
                    err.retry_after_secs(),
                );
                attempt += 1;
                retry_counter.fetch_add(1, Ordering::Relaxed);

                warn!(
                    provider = provider.provider_name(),
                    batch_idx,
                    attempt,
                    max_retries = config.max_retries,
                    delay_ms = delay.as_millis() as u64,
                    error = %err,
                    "Transient embedding error; retrying batch after backoff"
                );

                tokio::time::sleep(delay).await;
            }
            Err(err) => return Err(err),
        }
    }
}

/// Computes exponential backoff (`initial * 2^attempt`) with up to 25% deterministic jitter,
/// honoring server `Retry-After` hints and clamping to `max_backoff`.
fn compute_backoff_delay(
    attempt: usize,
    batch_idx: usize,
    initial_backoff: Duration,
    max_backoff: Duration,
    retry_after_secs: Option<u64>,
) -> Duration {
    let shift = (attempt as u32).min(16);
    let factor = 1_u32.checked_shl(shift).unwrap_or(u32::MAX);
    let exp_delay = initial_backoff.saturating_mul(factor);

    let base_delay = match retry_after_secs {
        Some(secs) => Duration::from_secs(secs).max(exp_delay),
        None => exp_delay,
    };

    let clamped = base_delay.min(max_backoff);
    if clamped.is_zero() {
        return clamped;
    }

    // Deterministic 0..25% jitter keyed by (batch_idx, attempt) to prevent synchronized bursts.
    let mix = ((batch_idx.wrapping_mul(31) ^ attempt.wrapping_mul(17)) % 25) as u32;
    let jitter = clamped / 100 * mix;
    clamped.saturating_add(jitter).min(max_backoff)
}
