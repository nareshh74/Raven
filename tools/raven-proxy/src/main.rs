//! Command-line entry point for the Raven data-plane process.

use clap::Parser;
use raven_proxy::{Config, Proxy};
use std::{
    net::{Ipv4Addr, SocketAddr},
    time::Duration,
};

#[derive(Parser)]
#[command(version, about)]
struct Args {
    #[arg(long, env = "RAVEN_PROXY_PORT", default_value_t = 18792)]
    port: u16,
    #[arg(long, env = "RAVEN_PROXY_ADMIN", default_value = "127.0.0.1:18796")]
    admin: SocketAddr,
    #[arg(long, default_value_t = 18860)]
    oauth_port: u16,
    #[arg(long, env = "RAVEN_PROXY_ADMIN_TOKEN", hide_env_values = true)]
    admin_token: String,
    #[arg(long, default_value_t = 3000)]
    cutover_hold_ms: u64,
    #[arg(long, default_value_t = 15000)]
    wake_budget_ms: u64,
    #[arg(long, default_value_t = 128)]
    queue_capacity: usize,
    #[arg(long, default_value = "127.0.0.1:18795")]
    wake_addr: SocketAddr,
    #[arg(
        long,
        env = "RAVEN_CTL_TOKEN",
        hide_env_values = true,
        conflicts_with = "wake_token_file"
    )]
    wake_token: Option<String>,
    #[arg(long)]
    wake_token_file: Option<std::path::PathBuf>,
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();
    let args = Args::parse();
    let mut config = Config::new(
        (Ipv4Addr::LOCALHOST, args.port).into(),
        args.admin,
        (Ipv4Addr::LOCALHOST, args.oauth_port).into(),
        args.admin_token,
    );
    config.cutover_hold = Duration::from_millis(args.cutover_hold_ms);
    config.wake_budget = Duration::from_millis(args.wake_budget_ms);
    config.queue_capacity = args.queue_capacity;
    config.wake_addr = args.wake_addr;
    config.wake_token = match args.wake_token_file {
        Some(path) => Some(std::fs::read_to_string(path)?.trim().to_owned()),
        None => args.wake_token,
    };
    let proxy = Proxy::bind(config).await?;
    tracing::info!(ingress = %proxy.ingress_addr, admin = %proxy.admin_addr, oauth = %proxy.oauth_addr, "Raven proxy listening");
    std::future::pending().await
}
