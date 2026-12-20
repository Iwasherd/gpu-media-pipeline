//! Configuration from the environment, validated once at startup.

use std::net::IpAddr;
use std::path::PathBuf;

use super::storage::S3Config;

pub const MIN_TOKEN_CHARS: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogFormat {
    Json,
    Text,
}

#[derive(Clone)]
pub enum StorageConfig {
    /// Objects on local disk, served by this process under `/objects/*`.
    Local {
        dir: PathBuf,
        public_base_url: String,
        /// `None` generates a random key at startup (URLs die on restart).
        signing_key: Option<String>,
    },
    S3(S3Config),
}

#[derive(Clone)]
pub struct Config {
    /// `None` runs the in-memory store (demo mode, state is lost on exit).
    pub database_url: Option<String>,
    pub database_max_connections: u32,
    pub admin_token: String,
    /// Listen address. Defaults to loopback so a bare run is never exposed.
    pub bind_addr: IpAddr,
    pub port: u16,
    pub storage: StorageConfig,
    pub log_format: LogFormat,
}

impl std::fmt::Debug for Config {
    /// Never prints secrets.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Config")
            .field("database", &self.database_url.is_some())
            .field("database_max_connections", &self.database_max_connections)
            .field("bind_addr", &self.bind_addr)
            .field("port", &self.port)
            .field(
                "storage",
                &match &self.storage {
                    StorageConfig::Local { .. } => "local",
                    StorageConfig::S3(_) => "s3",
                },
            )
            .field("log_format", &self.log_format)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("configuration error: {0}")]
pub struct ConfigError(pub String);

fn error(message: impl Into<String>) -> ConfigError {
    ConfigError(message.into())
}

impl Config {
    pub fn from_env() -> Result<Config, ConfigError> {
        Config::from_lookup(|key| std::env::var(key).ok())
    }

    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Config, ConfigError> {
        let get = |key: &str| {
            lookup(key)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let required = |key: &str| get(key).ok_or_else(|| error(format!("{key} is required")));

        let admin_token = required("ADMIN_TOKEN")?;
        if admin_token.chars().count() < MIN_TOKEN_CHARS {
            return Err(error(format!(
                "ADMIN_TOKEN must be at least {MIN_TOKEN_CHARS} characters"
            )));
        }
        let bind_addr = match get("BIND_ADDR") {
            None => IpAddr::from([127, 0, 0, 1]),
            Some(value) => value
                .parse()
                .map_err(|_| error("BIND_ADDR must be an IP address"))?,
        };
        let port = match get("PORT") {
            None => 8080,
            Some(value) => value
                .parse()
                .map_err(|_| error("PORT must be a port number"))?,
        };
        let database_max_connections = match get("DATABASE_MAX_CONNECTIONS") {
            None => 10,
            Some(value) => value
                .parse()
                .map_err(|_| error("DATABASE_MAX_CONNECTIONS must be a positive integer"))?,
        };
        let storage = match get("STORAGE").as_deref().unwrap_or("local") {
            "local" => StorageConfig::Local {
                dir: PathBuf::from(
                    get("LOCAL_STORAGE_DIR").unwrap_or_else(|| "./data/objects".to_string()),
                ),
                public_base_url: get("PUBLIC_BASE_URL")
                    .unwrap_or_else(|| format!("http://127.0.0.1:{port}")),
                signing_key: get("LOCAL_SIGNING_KEY"),
            },
            "s3" => StorageConfig::S3(S3Config {
                endpoint: required("S3_ENDPOINT")?,
                region: get("S3_REGION").unwrap_or_else(|| "us-east-1".to_string()),
                access_key: required("S3_ACCESS_KEY")?,
                secret_key: required("S3_SECRET_KEY")?,
                bucket: required("S3_BUCKET")?,
            }),
            other => return Err(error(format!("STORAGE must be local or s3, got {other:?}"))),
        };
        let log_format = match get("LOG_FORMAT").as_deref().unwrap_or("text") {
            "json" => LogFormat::Json,
            "text" => LogFormat::Text,
            other => {
                return Err(error(format!(
                    "LOG_FORMAT must be json or text, got {other:?}"
                )));
            }
        };
        Ok(Config {
            database_url: get("DATABASE_URL"),
            database_max_connections,
            admin_token,
            bind_addr,
            port,
            storage,
            log_format,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn config(pairs: &[(&str, &str)]) -> Result<Config, ConfigError> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Config::from_lookup(|key| map.get(key).cloned())
    }

    const TOKEN: &str = "0123456789abcdef0123";

    #[test]
    fn defaults_to_demo_mode_with_local_storage() {
        let config = config(&[("ADMIN_TOKEN", TOKEN)]).unwrap();
        assert!(config.database_url.is_none());
        assert_eq!(config.port, 8080);
        assert!(matches!(config.storage, StorageConfig::Local { .. }));
    }

    #[test]
    fn binds_to_loopback_unless_told_otherwise() {
        let default = config(&[("ADMIN_TOKEN", TOKEN)]).unwrap();
        assert_eq!(default.bind_addr, IpAddr::from([127, 0, 0, 1]));
        let open = config(&[("ADMIN_TOKEN", TOKEN), ("BIND_ADDR", "0.0.0.0")]).unwrap();
        assert_eq!(open.bind_addr, IpAddr::from([0, 0, 0, 0]));
        let v6 = config(&[("ADMIN_TOKEN", TOKEN), ("BIND_ADDR", "::1")]).unwrap();
        assert!(v6.bind_addr.is_ipv6());
        assert!(config(&[("ADMIN_TOKEN", TOKEN), ("BIND_ADDR", "not-an-ip")]).is_err());
    }

    #[test]
    fn rejects_a_short_admin_token() {
        assert!(config(&[("ADMIN_TOKEN", "short")]).is_err());
        assert!(config(&[]).is_err());
    }

    #[test]
    fn s3_needs_every_setting() {
        assert!(config(&[("ADMIN_TOKEN", TOKEN), ("STORAGE", "s3")]).is_err());
        let ok = config(&[
            ("ADMIN_TOKEN", TOKEN),
            ("STORAGE", "s3"),
            ("S3_ENDPOINT", "http://localhost:9000"),
            ("S3_ACCESS_KEY", "key"),
            ("S3_SECRET_KEY", "secret"),
            ("S3_BUCKET", "media"),
        ])
        .unwrap();
        assert!(matches!(ok.storage, StorageConfig::S3(_)));
    }

    #[test]
    fn debug_output_hides_secrets() {
        let printed = format!("{:?}", config(&[("ADMIN_TOKEN", TOKEN)]).unwrap());
        assert!(!printed.contains(TOKEN));
    }
}
