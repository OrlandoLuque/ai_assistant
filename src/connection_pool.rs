//! The HTTP connections, kept open to be used again.
//!
//! Opening one costs a round trip, and two or three more with TLS. What is asked
//! with [`UreqClient`](crate::http_client::UreqClient), which is everything in the
//! crate, goes through [`global_pool`]; another [`ConnectionPool`] is an
//! [`HttpClient`] with its own connections and limits.
//!
//! ```rust,no_run
//! use ai_assistant::{init_global_pool, ConnectionPool, HttpClient, HttpRequest, PoolConfig};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Before the first request: more than ten at once to the same server
//! init_global_pool(PoolConfig::default().with_max_idle_per_host(32))?;
//!
//! // Or one aside
//! let pool = ConnectionPool::new(PoolConfig::default());
//! let answer = pool.send(&HttpRequest::get("http://127.0.0.1:11434/api/tags"))?;
//! # Ok(())
//! # }
//! ```

use crate::http_client::{HttpClient, HttpRequest, HttpResponse, HttpStream};
use anyhow::{Context, Result};
use std::sync::{LazyLock, OnceLock};
use std::time::Duration;

/// How many connections wait to be used again, and for how long.
///
/// It is not a limit of how many there are at once: a request that finds none
/// waiting opens one. How long a request can take is said in each [`HttpRequest`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PoolConfig {
    /// To the same server. What is asked of it at once beyond this opens connections
    /// that are closed afterwards.
    pub max_idle_per_host: usize,
    /// To all of them. With 0 each request opens its own.
    pub max_idle: usize,
    /// A server closes them too, and one that it is closing while it is used again
    /// is a failed request: better less than what the servers wait.
    pub idle_timeout: Duration,
}

with_setters!(PoolConfig {
    with_max_idle_per_host -> max_idle_per_host: usize,
    with_max_idle -> max_idle: usize,
    with_idle_timeout -> idle_timeout: Duration,
});

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            max_idle_per_host: 10,
            max_idle: 50,
            idle_timeout: Duration::from_secs(15),
        }
    }
}

/// An [`HttpClient`] that keeps its connections. It is shared between threads.
#[derive(Debug)]
pub struct ConnectionPool {
    agent: ureq::Agent,
}

impl Default for ConnectionPool {
    fn default() -> Self {
        Self::new(PoolConfig::default())
    }
}

impl ConnectionPool {
    pub fn new(config: PoolConfig) -> Self {
        Self::with_verification(config, true)
    }

    /// The verification is of the pool and not of each request: the library does
    /// not keep a connection of a request that has its own.
    fn with_verification(config: PoolConfig, verify: bool) -> Self {
        let mut tls = ureq::tls::TlsConfig::builder();
        if !verify {
            tls = tls.disable_verification(true);
        }
        let settings = ureq::Agent::config_builder()
            .max_idle_connections_per_host(config.max_idle_per_host)
            .max_idle_connections(config.max_idle)
            .max_idle_age(config.idle_timeout)
            .tls_config(tls.build())
            // A status that is not 2xx comes with its body: see `HttpResponse`
            .http_status_as_error(false);
        Self {
            agent: ureq::Agent::new_with_config(settings.build()),
        }
    }

    fn run(&self, request: &HttpRequest) -> Result<ureq::http::Response<ureq::Body>> {
        let (method, url) = (request.method.as_str(), &request.url);
        let mut builder = ureq::http::Request::builder().method(method).uri(url);
        for (name, value) in &request.headers {
            builder = builder.header(name, value);
        }
        let http_request = builder
            .body(request.body.clone().unwrap_or_default())
            .map_err(|e| anyhow::anyhow!("bad {method} request for {url}: {e}"))?;

        let mut config = self
            .agent
            .configure_request(http_request)
            .timeout_global(Some(request.timeout));
        if let Some(connect) = request.connect_timeout {
            config = config.timeout_connect(Some(connect));
        }
        // `timeout_per_read` starts again with each read. `timeout_recv_body` is a
        // total for the body, which is what a slow download must not have
        if let Some(stall) = request.stall_timeout {
            config = config.timeout_per_read(Some(stall));
        }
        if let Some(max) = request.max_redirects {
            config = config.max_redirects(max);
        }
        self.agent
            .run(config.build())
            .with_context(|| format!("{method} {url}"))
    }
}

fn headers_of(response: &ureq::http::Response<ureq::Body>) -> Vec<(String, String)> {
    let headers = response.headers().iter();
    headers
        .map(|(name, value)| {
            let value = value.to_str().unwrap_or_default();
            (name.as_str().to_string(), value.to_string())
        })
        .collect()
}

impl HttpClient for ConnectionPool {
    fn send(&self, request: &HttpRequest) -> Result<HttpResponse> {
        let mut response = self.run(request)?;
        let body = response
            .body_mut()
            .with_config()
            .limit(request.max_body_bytes)
            .read_to_vec()
            .with_context(|| {
                format!(
                    "failed to read response body from {} (limit {} bytes)",
                    request.url, request.max_body_bytes
                )
            })?;
        Ok(HttpResponse {
            status: response.status().as_u16(),
            headers: headers_of(&response),
            body,
        })
    }

    fn send_streaming(&self, request: &HttpRequest) -> Result<HttpStream> {
        let response = self.run(request).context("streaming")?;
        Ok(HttpStream {
            status: response.status().as_u16(),
            headers: headers_of(&response),
            body: Box::new(response.into_body().into_reader()),
        })
    }
}

static GLOBAL_POOL: OnceLock<ConnectionPool> = OnceLock::new();

/// The connections that the whole crate shares.
pub fn global_pool() -> &'static ConnectionPool {
    GLOBAL_POOL.get_or_init(ConnectionPool::default)
}

/// Says how [`global_pool`] is, before anything asks for something.
///
/// # Errors
///
/// When it is already in use: it stays as it was.
pub fn init_global_pool(config: PoolConfig) -> Result<()> {
    let set = GLOBAL_POOL.set(ConnectionPool::new(config));
    set.map_err(|_| anyhow::anyhow!("the connection pool is already in use"))
}

/// The ones that do not check who answers, apart from the others.
pub(crate) fn unverified_pool() -> &'static ConnectionPool {
    static POOL: LazyLock<ConnectionPool> =
        LazyLock::new(|| ConnectionPool::with_verification(PoolConfig::default(), false));
    &POOL
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::MockHttpServer;

    /// How many connections three requests in a row open.
    fn opened_by(pool: &ConnectionPool) -> usize {
        let server = MockHttpServer::start();
        for _ in 0..3 {
            server.enqueue_json(200, serde_json::json!({}));
            pool.send(&HttpRequest::get(server.url())).unwrap();
        }
        server.connection_count()
    }

    #[test]
    fn the_connections_wait_as_the_configuration_says() {
        let config = PoolConfig::default();
        assert_eq!(opened_by(&ConnectionPool::new(config.clone())), 1);
        for closed in [
            config.clone().with_max_idle(0),
            config.clone().with_max_idle_per_host(0),
            config.with_idle_timeout(Duration::ZERO),
        ] {
            assert_eq!(
                opened_by(&ConnectionPool::new(closed.clone())),
                3,
                "{closed:?}"
            );
        }
    }

    #[test]
    fn the_ones_that_do_not_check_wait_too() {
        assert_eq!(opened_by(unverified_pool()), 1);
    }

    #[test]
    fn the_global_one_is_not_changed_once_in_use() {
        let _ = global_pool();
        assert!(init_global_pool(PoolConfig::default().with_max_idle(0)).is_err());
        assert_eq!(opened_by(global_pool()), 1);
    }
}
