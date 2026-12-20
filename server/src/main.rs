use std::net::SocketAddr;

use pipeline::bootstrap;
use pipeline::infrastructure::config::{Config, LogFormat};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() {
    let config = match Config::from_env() {
        Ok(config) => config,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(2);
        }
    };
    init_tracing(&config.log_format);

    let app = match bootstrap::build(&config).await {
        Ok(app) => app,
        Err(error) => {
            tracing::error!(%error, "startup failed");
            std::process::exit(1);
        }
    };
    let address = SocketAddr::new(config.bind_addr, config.port);
    let listener = match tokio::net::TcpListener::bind(address).await {
        Ok(listener) => listener,
        Err(error) => {
            tracing::error!(%error, %address, "cannot bind");
            std::process::exit(1);
        }
    };
    tracing::info!(%address, store = app.store, "pipeline server listening");
    if app.store == "memory" {
        tracing::warn!("DATABASE_URL is not set: state lives in memory and is lost on exit");
    }
    let served = axum::serve(listener, app.router)
        .with_graceful_shutdown(shutdown())
        .await;
    if let Err(error) = served {
        tracing::error!(%error, "server error");
        std::process::exit(1);
    }
}

fn init_tracing(format: &LogFormat) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let builder = tracing_subscriber::fmt().with_env_filter(filter);
    match format {
        LogFormat::Json => builder.json().init(),
        LogFormat::Text => builder.init(),
    }
}

async fn shutdown() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            signal.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}
