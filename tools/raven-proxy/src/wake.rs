//! Coalesced wake requests sent to the host Control Plane.

use crate::{full, State};
use hyper::{header, Method, Request};
use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
use tokio::time::{sleep_until, timeout_at, Instant};

const FAIL_BACKOFF: std::time::Duration = std::time::Duration::from_millis(500);

pub type WakeHook = Arc<dyn Fn(String) -> Pin<Box<dyn Future<Output = bool> + Send>> + Send + Sync>;

#[derive(Default)]
pub(crate) struct Flight(AtomicBool);

pub(crate) fn trigger(state: &Arc<State>, lane: &str, flight: Arc<Flight>) {
    if flight.0.swap(true, Ordering::AcqRel) {
        return;
    }
    let state = state.clone();
    let lane = lane.to_owned();
    tokio::spawn(async move {
        let until = Instant::now() + state.config.wake_budget;
        tokio::select! {
            _ = state.shutdown.cancelled() => (),
            _ = async {
                if matches!(timeout_at(until, wake(&state, &lane)).await, Ok(true)) {
                    sleep_until(until).await;
                } else {
                    tracing::warn!(lane, "lane wake request failed or timed out");
                    // failure: short bounded backoff, then allow a retry
                    sleep_until(until.min(Instant::now() + FAIL_BACKOFF)).await;
                }
            } => (),
        }
        flight.0.store(false, Ordering::Release);
    });
}

async fn wake(state: &State, lane: &str) -> bool {
    if let Some(hook) = &state.config.wake_hook {
        return hook(lane.into()).await;
    }
    let mut request = Request::builder().method(Method::POST).uri(format!(
        "http://{}/v1/lanes/{lane}/wake",
        state.config.wake_addr
    ));
    if let Some(token) = &state.config.wake_token {
        request = request.header(header::AUTHORIZATION, format!("Bearer {token}"));
    }
    let Ok(request) = request.body(full("")) else {
        return false;
    };
    match state.client.request(request).await {
        Ok(response) => response.status().is_success(),
        Err(error) => {
            crate::log_io("wake callback", &error);
            false
        }
    }
}
