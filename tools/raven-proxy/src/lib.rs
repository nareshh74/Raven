//! Loopback data plane for Raven lane routes and OAuth callbacks.

mod admin;
mod oauth;
mod proxy;
mod routes;
mod wake;
mod ws;

use arc_swap::ArcSwap;
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Full};
use hyper::body::{Bytes, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::client::legacy::{connect::HttpConnector, Client};
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use routes::{LaneRuntime, RouteTable};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::error::Error;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::{watch, Mutex, Semaphore};
use tokio_util::sync::CancellationToken;

pub use wake::WakeHook;

type BoxError = Box<dyn Error + Send + Sync>;
type Body = UnsyncBoxBody<Bytes, BoxError>;

pub struct Config {
    pub ingress_addr: SocketAddr,
    pub admin_addr: SocketAddr,
    pub oauth_addr: SocketAddr,
    pub admin_token: String,
    pub cutover_hold: Duration,
    pub wake_budget: Duration,
    pub queue_capacity: usize,
    pub wake_addr: SocketAddr,
    pub wake_token: Option<String>,
    pub wake_hook: Option<WakeHook>,
}

impl Config {
    pub fn new(
        ingress_addr: SocketAddr,
        admin_addr: SocketAddr,
        oauth_addr: SocketAddr,
        admin_token: String,
    ) -> Self {
        Self {
            ingress_addr,
            admin_addr,
            oauth_addr,
            admin_token,
            cutover_hold: Duration::from_secs(3),
            wake_budget: Duration::from_secs(15),
            queue_capacity: 128,
            wake_addr: SocketAddr::from(([127, 0, 0, 1], 18795)),
            wake_token: None,
            wake_hook: None,
        }
    }
}

struct State {
    config: Config,
    bound: [SocketAddr; 3],
    routes: ArcSwap<RouteTable>,
    oauth: ArcSwap<BTreeMap<String, oauth::CallbackRoute>>,
    oauth_claims: oauth::Claims,
    update: Mutex<()>,
    changed: watch::Sender<()>,
    queue: Semaphore,
    client: Client<HttpConnector, Body>,
    shutdown: CancellationToken,
}

pub struct Proxy {
    pub ingress_addr: SocketAddr,
    pub admin_addr: SocketAddr,
    pub oauth_addr: SocketAddr,
    shutdown: CancellationToken,
}

impl Proxy {
    pub async fn bind(config: Config) -> io::Result<Self> {
        if [
            config.ingress_addr,
            config.admin_addr,
            config.oauth_addr,
            config.wake_addr,
        ]
        .iter()
        .any(|addr| !addr.ip().is_loopback())
            || !config
                .admin_token
                .bytes()
                .all(|byte| byte.is_ascii_graphic())
            || config.admin_token.is_empty()
            || !(Duration::from_secs(1)..=Duration::from_secs(5)).contains(&config.cutover_hold)
            || config.wake_budget.is_zero()
            || !(1..=Semaphore::MAX_PERMITS).contains(&config.queue_capacity)
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "expected loopback addresses, an admin bearer, a 1-5s hold, and a positive wake budget and queue capacity"));
        }
        let ingress = TcpListener::bind(config.ingress_addr).await?;
        let admin = TcpListener::bind(config.admin_addr).await?;
        let oauth = TcpListener::bind(config.oauth_addr).await?;
        let server = Self {
            ingress_addr: ingress.local_addr()?,
            admin_addr: admin.local_addr()?,
            oauth_addr: oauth.local_addr()?,
            shutdown: CancellationToken::new(),
        };
        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(Duration::from_secs(3)));
        let state = Arc::new(State {
            bound: [server.ingress_addr, server.admin_addr, server.oauth_addr],
            queue: Semaphore::new(config.queue_capacity),
            config,
            routes: ArcSwap::default(),
            oauth: ArcSwap::default(),
            oauth_claims: Default::default(),
            update: Mutex::new(()),
            changed: watch::channel(()).0,
            client: Client::builder(TokioExecutor::new())
                .pool_timer(TokioTimer::new())
                .retry_canceled_requests(false)
                .build(connector),
            shutdown: server.shutdown.clone(),
        });
        for (listener, surface) in [
            (ingress, Surface::Ingress),
            (admin, Surface::Admin),
            (oauth, Surface::OAuth),
        ] {
            tokio::spawn(serve(
                state.clone(),
                listener,
                surface,
                CancellationToken::new(),
            ));
        }
        Ok(server)
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.shutdown.cancel();
    }
}

#[derive(Clone)]
enum Surface {
    Ingress,
    Dedicated(String, Arc<LaneRuntime>, CancellationToken),
    Admin,
    OAuth,
}

async fn serve(
    state: Arc<State>,
    listener: TcpListener,
    surface: Surface,
    stop: CancellationToken,
) {
    loop {
        let accepted = tokio::select! {
            biased;
            _ = state.shutdown.cancelled() => break,
            _ = stop.cancelled() => break,
            result = listener.accept() => result,
        };
        let stream = match accepted {
            Ok((stream, _)) => stream,
            Err(error) => {
                log_io("accept", &error);
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        let state = state.clone();
        let surface = surface.clone();
        tokio::spawn(async move {
            let shutdown = state.shutdown.clone();
            let connection = http1::Builder::new()
                .timer(TokioTimer::new())
                .header_read_timeout(Duration::from_secs(10))
                .serve_connection(
                    TokioIo::new(stream),
                    service_fn(move |request| dispatch(state.clone(), surface.clone(), request)),
                )
                .with_upgrades();
            tokio::select! {
                _ = shutdown.cancelled() => (),
                result = connection => if let Err(error) = result { log_io("client HTTP", &error); },
            }
        });
    }
}

fn dispatch(
    state: Arc<State>,
    surface: Surface,
    request: Request<Incoming>,
) -> Pin<Box<dyn Future<Output = Result<Response<Body>, Infallible>> + Send>> {
    Box::pin(async move {
        Ok(match surface {
            Surface::Ingress => proxy::ingress(state, None, request).await,
            Surface::Dedicated(lane, runtime, stop) => {
                if stop.is_cancelled() {
                    reply(StatusCode::NOT_FOUND, "dedicated listener removed")
                } else {
                    proxy::ingress(state, Some((lane, runtime)), request).await
                }
            }
            Surface::Admin => admin::handle(&state, request).await,
            Surface::OAuth => oauth::handle(&state, request).await,
        })
    })
}

fn full(data: impl Into<Bytes>) -> Body {
    Full::new(data.into())
        .map_err(|never| match never {})
        .boxed_unsync()
}

fn reply(status: StatusCode, text: &'static str) -> Response<Body> {
    let mut response = Response::new(full(text));
    *response.status_mut() = status;
    response
}

fn log_io(context: &str, error: &(dyn Error + 'static)) {
    if is_disconnect(error) {
        tracing::debug!(context, error = %error, "peer disconnected");
    } else {
        tracing::error!(context, error = %error, "proxy I/O failed");
    }
}

fn is_disconnect(error: &(dyn Error + 'static)) -> bool {
    let mut source = Some(error);
    while let Some(cause) = source {
        if let Some(io) = cause.downcast_ref::<io::Error>() {
            if io.raw_os_error() == Some(10054)
                || matches!(
                    io.kind(),
                    io::ErrorKind::ConnectionReset | io::ErrorKind::BrokenPipe
                )
            {
                return true;
            }
        }
        source = cause.source();
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_reset_is_expected_but_refused_connection_is_not() {
        assert!(is_disconnect(&io::Error::from_raw_os_error(10054)));
        assert!(!is_disconnect(&io::Error::from(
            io::ErrorKind::ConnectionRefused
        )));
    }
}
