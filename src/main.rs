mod deepseek;
mod openai;
mod pow;
mod server;
mod tools;

use std::sync::Arc;

use clap::Parser;

/// OpenAI-compatible API server backed by chat.deepseek.com.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Port to listen on.
    #[arg(short, long, env = "PORT", default_value_t = 8080)]
    port: u16,
    /// Address to bind. The API has no authentication, so keep this on localhost unless you add your own protection.
    #[arg(long, env = "HOST", default_value = "127.0.0.1")]
    host: String,
    /// DeepSeek account email.
    #[arg(long, env = "DEEPSEEK_EMAIL", requires = "password")]
    email: Option<String>,
    /// DeepSeek account password.
    #[arg(long, env = "DEEPSEEK_PASSWORD", hide_env_values = true, requires = "email")]
    password: Option<String>,
    /// `userToken` from the browser's localStorage (for Google/Apple sign-in accounts, or captcha/SMS logins).
    #[arg(long, env = "DEEPSEEK_TOKEN", hide_env_values = true, conflicts_with_all = ["email", "password"])]
    token: Option<String>,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();
    let args = Args::parse();

    let creds = args.email.zip(args.password);
    if args.token.is_none() && creds.is_none() {
        eprintln!("error: provide --email and --password, or --token (see --help)");
        std::process::exit(2);
    }

    let client = match deepseek::Client::new(args.token, creds).await {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    let client = Arc::new(client);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: cannot bind {addr}: {e}");
            std::process::exit(1);
        }
    };
    tracing::info!("listening on http://{addr}/v1");
    axum::serve(listener, server::router(client))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .unwrap();

}
