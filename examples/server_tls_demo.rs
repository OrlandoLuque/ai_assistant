//! Example: server_tls_demo -- Demonstrates HTTPS server configuration.
//!
//! Run with: cargo run --example server_tls_demo --features "server-tls"
//!
//! This example showcases TLS configuration for the embedded HTTP server:
//! TlsConfig, load_tls_config, ServerConfig with TLS, AuthConfig, and CorsConfig.
//! No real TLS certificates are required — the example demonstrates the
//! configuration API and validates error handling for missing cert files.

use ai_assistant::{load_tls_config, AiServer, AuthConfig, CorsConfig, ServerConfig, TlsConfig};

fn main() {
    println!("==========================================================");
    println!("  ai_assistant -- Server TLS Configuration Demo");
    println!("==========================================================\n");

    // ------------------------------------------------------------------
    // 1. TLS Configuration
    // ------------------------------------------------------------------
    println!("--- 1. TlsConfig ---\n");

    let tls_config = TlsConfig::new("/path/to/server.crt", "/path/to/server.key");

    println!("  cert_path: {}", tls_config.cert_path);
    println!("  key_path:  {}", tls_config.key_path);

    // Attempt to load TLS config — will fail gracefully since files don't exist
    match load_tls_config(&tls_config) {
        Ok(_config) => println!("  TLS config loaded successfully"),
        Err(e) => println!("  Expected error (no cert files): {}", e),
    }

    // ------------------------------------------------------------------
    // 2. ServerConfig with TLS
    // ------------------------------------------------------------------
    println!("\n--- 2. ServerConfig with TLS ---\n");

    let auth = AuthConfig::default()
        .with_enabled(true)
        .with_bearer_tokens(vec!["my-secret-token".to_string()])
        .with_api_keys(vec!["api-key-12345".to_string()])
        .with_exempt_paths(vec!["/health".to_string()]);
    let words = |all: &[&str]| all.iter().map(|one| one.to_string()).collect::<Vec<_>>();
    let cors = CorsConfig::default()
        .with_allowed_origins(words(&["https://myapp.example.com"]))
        .with_allowed_methods(words(&["GET", "POST", "OPTIONS"]))
        .with_allowed_headers(words(&["Content-Type", "Authorization"]))
        .with_max_age_secs(3600)
        .with_allow_credentials(true);
    let config = ServerConfig::default()
        .with_host("0.0.0.0".to_string())
        .with_port(8443)
        .with_tls(Some(TlsConfig::new(
            "./certs/server.crt",
            "./certs/server.key",
        )))
        .with_auth(auth)
        .with_cors(cors);

    println!("  Bind address: {}", config.bind_address());
    println!("  TLS enabled:  {}", config.tls.is_some());
    println!("  Auth enabled:  {}", config.auth.enabled);
    println!("  CORS origins:  {:?}", config.cors.allowed_origins);
    println!("  Max body size: {} bytes", config.max_body_size);

    // ------------------------------------------------------------------
    // 3. Plain HTTP vs HTTPS comparison
    // ------------------------------------------------------------------
    println!("\n--- 3. Plain HTTP vs HTTPS ---\n");

    let http_config = ServerConfig::default();
    println!(
        "  HTTP  -> {}  (TLS: {})",
        http_config.bind_address(),
        http_config.tls.is_some()
    );

    let https_config = ServerConfig::default()
        .with_port(8443)
        .with_tls(Some(TlsConfig::new(
            "./certs/server.crt",
            "./certs/server.key",
        )));
    println!(
        "  HTTPS -> {}  (TLS: {})",
        https_config.bind_address(),
        https_config.tls.is_some()
    );

    // ------------------------------------------------------------------
    // 4. Server creation (does not start — just instantiates)
    // ------------------------------------------------------------------
    println!("\n--- 4. AiServer instantiation ---\n");

    // Create with plain HTTP (no TLS) so it succeeds without cert files
    let plain_config = ServerConfig::default();
    let server = AiServer::new(plain_config);
    println!("  Server created (plain HTTP, not started)");

    // Demonstrate shutdown on a server that hasn't started
    server.shutdown();
    println!("  Server shutdown called (no-op since not running)");

    // ------------------------------------------------------------------
    // 5. Self-signed certificate generation guide
    // ------------------------------------------------------------------
    println!("\n--- 5. Generating Self-Signed Certificates ---\n");

    println!("  To create self-signed certs for testing:\n");
    println!("  openssl req -x509 -newkey rsa:4096 -keyout server.key \\");
    println!("    -out server.crt -days 365 -nodes \\");
    println!("    -subj '/CN=localhost'\n");
    println!("  Then set TlsConfig {{ cert_path: \"server.crt\", key_path: \"server.key\" }}");
    println!("  and the server will accept HTTPS connections.");

    // ------------------------------------------------------------------
    println!("\n==========================================================");
    println!("  server-tls demo complete.");
    println!("  Capabilities: TLS config, cert loading, auth,");
    println!("    CORS, HTTPS server creation.");
    println!("==========================================================");
}
