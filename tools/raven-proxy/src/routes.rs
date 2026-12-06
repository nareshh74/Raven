//! Atomic lane snapshots, bounded admission, and stream-generation tracking.

use crate::{wake, State};
use hyper::{header, HeaderMap, StatusCode};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, net::SocketAddr, sync::Arc};
use tokio::{
    sync::watch,
    time::{timeout_at, Instant},
};
use tokio_util::sync::CancellationToken;

pub(crate) type RouteTable = BTreeMap<String, Route>;

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum LaneState {
    #[serde(alias = "Active")]
    Active,
    #[serde(alias = "CutoverHold", alias = "cutover_hold")]
    CutoverHold,
    #[serde(alias = "Sleeping")]
    Sleeping,
    #[serde(alias = "Unavailable")]
    Unavailable,
}

#[derive(Clone, Serialize)]
pub(crate) struct Route {
    pub state: LaneState,
    pub upstream: Option<SocketAddr>,
    pub dedicated_port: Option<u16>,
    #[serde(skip)]
    pub listener: Option<CancellationToken>,
    #[serde(skip)]
    pub runtime: Arc<LaneRuntime>,
    #[serde(skip)]
    pub generation: u64,
    #[serde(skip)]
    pub last_active: Option<SocketAddr>,
    #[serde(skip)]
    pub wake: Option<Arc<wake::Flight>>,
}

#[derive(Default)]
pub(crate) struct LaneRuntime {
    pub retired: watch::Sender<u64>,
}

impl Route {
    pub fn retire_old_streams(&self) {
        self.runtime.retired.send_replace(self.generation - 1);
    }

    pub async fn retired(&self) {
        let mut retired = self.runtime.retired.subscribe();
        let _ = retired
            .wait_for(|generation| *generation >= self.generation)
            .await;
    }
}

pub(crate) fn valid_lane(lane: &str) -> bool {
    !lane.is_empty()
        && lane.len() <= 63
        && !lane.starts_with('-')
        && !lane.ends_with('-')
        && lane
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

/// Dedicated listener: only this lane's hostname or a literal loopback host/localhost.
pub(crate) fn dedicated_host_ok(headers: &HeaderMap, lane: &str) -> bool {
    let Some(l) = host_lane(headers) else { return false };
    if l == lane {
        return true;
    }
    let host = headers
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.parse::<hyper::http::uri::Authority>().ok())
        .map(|a| a.host().to_ascii_lowercase())
        .unwrap_or_default();
    !host.ends_with(".localhost")
}

pub(crate) fn host_lane(headers: &HeaderMap) -> Option<String> {
    let hosts = headers.get_all(header::HOST);
    let mut hosts = hosts.iter();
    let authority = hosts
        .next()?
        .to_str()
        .ok()?
        .parse::<hyper::http::uri::Authority>()
        .ok()?;
    if hosts.next().is_some() || authority.as_str().contains('@') {
        return None;
    }
    let host = authority.host().to_ascii_lowercase();
    if let Some(lane) = host
        .strip_suffix(".localhost")
        .filter(|lane| valid_lane(lane))
    {
        Some(lane.to_owned())
    } else if host == "localhost"
        || host
            .trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
    {
        Some("prod".into())
    } else {
        None
    }
}

pub(crate) async fn admit(
    state: &Arc<State>,
    lane: &str,
    dedicated: Option<&Arc<LaneRuntime>>,
) -> Result<Route, StatusCode> {
    let mut changed = state.changed.subscribe();
    let began = Instant::now();
    let mut deadline = None;
    let mut queued = None;
    let mut identity = dedicated.cloned();
    loop {
        let route = state
            .routes
            .load()
            .get(lane)
            .cloned()
            .ok_or(StatusCode::NOT_FOUND)?;
        let runtime = identity.get_or_insert_with(|| route.runtime.clone());
        if !Arc::ptr_eq(runtime, &route.runtime) {
            return Err(StatusCode::NOT_FOUND);
        }
        if deadline.is_some_and(|until| Instant::now() >= until) {
            return Err(StatusCode::SERVICE_UNAVAILABLE);
        }
        let budget = match route.state {
            LaneState::Active => return Ok(route),
            LaneState::Unavailable => return Err(StatusCode::SERVICE_UNAVAILABLE),
            LaneState::CutoverHold => state.config.cutover_hold,
            LaneState::Sleeping => state.config.wake_budget,
        };
        if queued.is_none() {
            queued = Some(
                state
                    .queue
                    .try_acquire()
                    .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?,
            );
        }
        let until = deadline.get_or_insert(began + budget);
        *until = (*until).min(Instant::now() + budget);
        if let Some(flight) = route.wake {
            wake::trigger(state, lane, flight);
        }
        timeout_at(*until, changed.changed())
            .await
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    }
}
