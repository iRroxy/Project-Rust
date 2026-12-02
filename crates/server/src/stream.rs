use crate::state::AppState;
use ai_core::TokenStream;
use axum::extract::State;
use axum::response::{
    Sse,
    sse::{Event, KeepAlive},
};
use std::{convert::Infallible, time::Duration};
use tokio::sync::mpsc;
use tokio_stream::{Stream, StreamExt, wrappers::ReceiverStream};

type EventSender = mpsc::Sender<Result<Event, Infallible>>;

pub(crate) fn delta_event(text: &str) -> Result<Event, axum::Error> {
    Event::default().event("delta").json_data(text)
}

/// Own the upstream so it is dropped before the caller persists a reply.
pub async fn stream_reply(
    tx: &EventSender,
    mut upstream: TokenStream,
    first_event: Option<Event>,
    text: &mut String,
    on_first_token: impl FnOnce(),
) -> anyhow::Result<bool> {
    if let Some(event) = first_event
        && tx.send(Ok(event)).await.is_err()
    {
        return Ok(false);
    }

    let mut on_first_token = Some(on_first_token);
    loop {
        let next = tokio::select! {
            biased;
            _ = tx.closed() => return Ok(false),
            next = upstream.next() => next,
        };
        let Some(chunk) = next else {
            return Ok(true);
        };
        let chunk = chunk?;
        if !chunk.is_empty()
            && let Some(on_first_token) = on_first_token.take()
        {
            on_first_token();
        }
        text.push_str(&chunk);
        let event = delta_event(&chunk)?;
        if tx.send(Ok(event)).await.is_err() {
            return Ok(false);
        }
    }
}

pub async fn send_reply_error(tx: &EventSender) {
    let event = Event::default().event("error").data(
        r#"{"error":{"code":"INTERNAL_ERROR","message":"Unable to complete streaming reply"}}"#,
    );
    let _ = tx.send(Ok(event)).await;
}

pub async fn demo(
    State(state): State<AppState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(4);

    state.background_tasks.spawn(async move {
        let words = ["Rust", "streams", "tokens", "with", "SSE"];

        for word in words.into_iter().cycle().take(25) {
            tokio::time::sleep(Duration::from_millis(200)).await;

            let event = Event::default().data(word);

            if tx.send(Ok(event)).await.is_err() {
                // 客户端断开，接收端已销毁，停止生成。
                break;
            }
        }
    });

    Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default())
}
