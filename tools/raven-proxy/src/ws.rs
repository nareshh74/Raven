//! Bidirectional WebSocket relay with controlled service-restart closes.

use crate::{log_io, routes::Route};
use futures_util::{SinkExt, StreamExt};
use hyper::upgrade::OnUpgrade;
use hyper_util::rt::TokioIo;
use std::time::Duration;
use tokio::time::timeout;
use tokio_tungstenite::{
    tungstenite::{
        self,
        protocol::{frame::coding::CloseCode, CloseFrame, Message, Role},
    },
    WebSocketStream,
};
use tokio_util::sync::CancellationToken;

pub(crate) async fn relay(
    client: OnUpgrade,
    upstream: OnUpgrade,
    route: Route,
    shutdown: CancellationToken,
) {
    let (client, upstream) = match tokio::try_join!(client, upstream) {
        Ok(sockets) => sockets,
        Err(error) => {
            log_io("WebSocket upgrade", &error);
            return;
        }
    };
    let client = WebSocketStream::from_raw_socket(TokioIo::new(client), Role::Server, None).await;
    let upstream =
        WebSocketStream::from_raw_socket(TokioIo::new(upstream), Role::Client, None).await;
    let (mut to_client, mut from_client) = client.split();
    let (mut to_upstream, mut from_upstream) = upstream.split();
    let client_to_upstream = async {
        while let Some(message) = from_client.next().await {
            match message? {
                message @ (Message::Text(_) | Message::Binary(_)) => {
                    to_upstream.send(message).await?
                }
                Message::Close(frame) => {
                    to_upstream.send(Message::Close(frame)).await?;
                    break;
                }
                _ => (),
            }
        }
        Ok(())
    };
    let upstream_to_client = async {
        while let Some(message) = from_upstream.next().await {
            match message? {
                message @ (Message::Text(_) | Message::Binary(_)) => {
                    to_client.send(message).await?
                }
                Message::Close(frame) => {
                    to_client.send(Message::Close(frame)).await?;
                    break;
                }
                _ => (),
            }
        }
        Ok(())
    };
    let result = tokio::select! {
        biased;
        _ = shutdown.cancelled() => return,
        _ = route.retired() => None,
        result = client_to_upstream => Some(result),
        result = upstream_to_client => Some(result),
    };
    if let Some(result) = result {
        match result {
            Err(
                tungstenite::Error::ConnectionClosed
                | tungstenite::Error::AlreadyClosed
                | tungstenite::Error::Protocol(
                    tungstenite::error::ProtocolError::ResetWithoutClosingHandshake,
                ),
            ) => tracing::debug!("WebSocket peer disconnected"),
            Err(tungstenite::Error::Io(error)) => log_io("WebSocket relay", &error),
            Err(error) => log_io("WebSocket relay", &error),
            Ok(()) => {
                let _ = timeout(Duration::from_secs(1), async {
                    tokio::join!(to_client.flush(), to_upstream.flush())
                })
                .await;
            }
        }
    } else {
        let close = Message::Close(Some(CloseFrame {
            code: CloseCode::Restart,
            reason: "Service Restart".into(),
        }));
        let _ = timeout(Duration::from_secs(1), async {
            tokio::join!(to_client.send(close.clone()), to_upstream.send(close))
        })
        .await;
        // Let the client read the 1012 frame and answer with its close before the socket drops;
        // an immediate drop can surface as WSAECONNRESET on Windows. Short so cutover stays fast.
        let _ = timeout(Duration::from_millis(250), async {
            while let Some(Ok(m)) = from_client.next().await {
                if matches!(m, Message::Close(_)) {
                    break;
                }
            }
        })
        .await;
    }
}
