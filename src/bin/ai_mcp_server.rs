//! `ai_mcp_server` — an MCP server over stdio, speaking JSON-RPC 2.0.
//!
//! This is what `examples/mcp_server.rs` was not. That example builds a server, registers
//! a made-up weather tool, hands it two canned requests and prints the answers. It
//! demonstrates the API; it never reads a byte from stdin, so nothing can connect to it.
//! This binary is the transport: it reads newline-delimited JSON-RPC from stdin and
//! writes replies to stdout, which is how Claude Desktop, Claude Code and the rest of the
//! MCP ecosystem launch a local server.
//!
//! # stdout belongs to the protocol
//!
//! On a stdio transport, **anything written to stdout that is not a JSON-RPC frame
//! corrupts the session**. The client is parsing that stream. A stray `println!`, a
//! progress bar, a warning from a dependency — any of them desynchronises the peer, and
//! the failure surfaces as "the server disconnected", nowhere near its cause.
//!
//! So: every human-facing byte this binary emits goes to **stderr**. That is a constraint
//! on the whole call tree, not just on this file, which is why the tool sets registered
//! below are chosen from the ones that do not print.
//!
//! Document parsing was absent for that reason until V356: `pdf-extract` 0.7.12 wrote
//! eleven `println!` straight to stdout, and under this transport that is not cosmetic
//! noise, it is a protocol violation. **0.12.1 writes none** — upstream removed them, and
//! the only one left is commented out inside a macro that expands to nothing. The blocker
//! is gone; registering the document tools here is now a decision rather than an
//! impossibility, and it has not been taken yet (N52 still has extraction *quality*
//! unmeasured).
//!
//! # Usage
//!
//! ```text
//! ai_mcp_server                     # serve on stdio (what a client does)
//! ai_mcp_server --list-tools        # print the registered tools and exit
//! ai_mcp_server --db tasks.sqlite   # task store location
//! ai_mcp_server --allow-config-writes
//! ai_mcp_server --table ventas=ventas.csv --table stock=stock.parquet
//! ```
//!
//! Registering it with a client:
//!
//! ```json
//! { "mcpServers": { "ai_assistant": { "command": "ai_mcp_server", "args": [] } } }
//! ```

use ai_assistant::mcp_protocol::McpServer;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const NAME: &str = "ai_assistant";
const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg_attr(test, derive(Debug))]
struct Options {
    list_tools: bool,
    db_path: PathBuf,
    allow_config_writes: bool,
    /// Tables to load, as `(name in SQL, file on disk)`.
    ///
    /// A `Vec` of pairs and not a map: the order the operator wrote them in is
    /// the order they load, so the first error names the first bad file rather
    /// than whichever one a hash map happened to reach first.
    tables: Vec<(String, PathBuf)>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            list_tools: false,
            db_path: PathBuf::from("ai_assistant_tasks.sqlite"),
            allow_config_writes: false,
            tables: Vec::new(),
        }
    }
}

fn print_help() {
    // stderr, like everything else here: --help on stdout would be the first thing to
    // corrupt the stream if a client ever passed the flag through.
    eprintln!(
        "\
ai_mcp_server {VERSION} — MCP server over stdio (JSON-RPC 2.0)

USAGE:
    ai_mcp_server [OPTIONS]

OPTIONS:
    --list-tools             Print the registered tool names and exit
    --db <PATH>              Task store database (default: ai_assistant_tasks.sqlite)
    --allow-config-writes    Let the config tools modify configuration (default: read-only)
    --table <NAME=PATH>      Load a CSV or Parquet file as a queryable table (repeatable)
    -h, --help               Show this help

The table tools cannot open a file by themselves, on purpose: a model that could name
any path would be able to read any spreadsheet on this machine and hand it back through
query results. --table is how you choose what is queryable, and the name you give is
the name to use in SQL.

With no options it serves on stdio: newline-delimited JSON-RPC on stdin, replies on
stdout. Diagnostics always go to stderr, because stdout belongs to the protocol."
    );
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut opts = Options::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--list-tools" => opts.list_tools = true,
            "--allow-config-writes" => opts.allow_config_writes = true,
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            "--table" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| "--table needs NAME=PATH".to_string())?;
                // `split_once` and not `split`: a Windows path contains no `=`,
                // but a filename can, and splitting on every one would silently
                // load the wrong file.
                let (name, path) = value
                    .split_once('=')
                    .ok_or_else(|| format!("--table needs NAME=PATH, got: {value}"))?;
                if name.is_empty() || path.is_empty() {
                    return Err(format!(
                        "--table needs both a name and a path, got: {value}"
                    ));
                }
                opts.tables.push((name.to_string(), PathBuf::from(path)));
            }
            "--db" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| "--db needs a path".to_string())?
                    .clone();
                opts.db_path = PathBuf::from(value);
            }
            other => {
                // An unknown flag is an error, not something to fold into a positional
                // argument. The CLI-drift audit (N-documented_cli) found exactly that
                // failure mode elsewhere: the command "works" and answers a different
                // question than the one asked.
                return Err(format!("unknown argument: {other}"));
            }
        }
        i += 1;
    }
    Ok(opts)
}

/// Build the server with every tool set this build can offer.
///
/// Returns the server and the list of tool sets that were *not* registered, each with the
/// reason. Saying "the research tools are absent because this build lacks `research`" is
/// worth more than silently serving a shorter list: a client that cannot find a tool
/// otherwise has no way to tell a missing feature from a bug.
fn build_server(opts: &Options) -> (McpServer, Vec<String>) {
    use ai_assistant::mcp_publish::{PublishConfig, ToolGroup};

    let mut server = McpServer::new(NAME, VERSION);
    let mut absent: Vec<String> = Vec::new();

    // What the operator lets this server offer. A missing file means the
    // risk-based defaults; a malformed one is fatal rather than ignored,
    // because quietly falling back would publish groups they may have been
    // trying to withhold.
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    let publish = match PublishConfig::load_beside(&exe_dir) {
        Ok(found) => found.unwrap_or_default(),
        Err(e) => {
            // Refusing to start is the right answer here: serving a tool list
            // built from guessed policy is worse than serving none.
            eprintln!("[mcp] {e}");
            eprintln!("[mcp] refusing to start: fix the file or remove it to use the defaults");
            std::process::exit(2);
        }
    };

    // Everything the policy withholds, reported like any other absence. A
    // client that cannot find a tool has no way to tell policy from a bug.
    for (group, reason) in publish.withheld() {
        absent.push(format!("{} tools: {reason}", group.key()));
    }

    // --- Configuration tools ---
    if publish.publishes(ToolGroup::Config) {
        let config = ai_assistant::config_file::default_config_path();
        let loaded = if config.exists() {
            ai_assistant::config_file::load_config(&config).unwrap_or_else(|e| {
                let file = config.display();
                absent.push(format!("your configuration: {file} was not read: {e}"));
                Default::default()
            })
        } else {
            Default::default()
        };
        ai_assistant::register_config_tools(
            &mut server,
            Arc::new(Mutex::new(loaded)),
            opts.allow_config_writes,
        );
        if !opts.allow_config_writes {
            absent.push(
                "config writes are disabled (pass --allow-config-writes to enable)".to_string(),
            );
        }
    }

    // --- Task tools ---
    if publish.publishes(ToolGroup::Tasks) {
        match ai_assistant::mcp_task_tools::UserTaskStore::open(&opts.db_path) {
            Ok(store) => {
                ai_assistant::mcp_task_tools::register_task_tools(
                    &mut server,
                    Arc::new(Mutex::new(store)),
                );
            }
            Err(e) => {
                // Do not abort: a broken task store is a reason to serve fewer tools, not a
                // reason to serve none. Reported so it is not mistaken for a shorter build.
                absent.push(format!(
                    "task tools: could not open {} ({e})",
                    opts.db_path.display()
                ));
            }
        }
    }

    // --- Benchmark tools ---
    #[cfg(feature = "eval")]
    if publish.publishes(ToolGroup::Benchmarks) {
        ai_assistant::mcp_protocol::register_benchmark_tools(&mut server);
    }
    #[cfg(not(feature = "eval"))]
    absent.push("benchmark tools: built without the `eval` feature".to_string());

    // --- Knowledge tools ---
    #[cfg(feature = "rag")]
    if publish.publishes(ToolGroup::Knowledge) {
        let rag_db = PathBuf::from("ai_assistant_rag.db");
        ai_assistant::mcp_protocol::knowledge_tools::register_knowledge_tools(
            &mut server,
            rag_db,
            None,
        );
    }
    #[cfg(not(feature = "rag"))]
    absent.push("knowledge tools: built without the `rag` feature".to_string());

    // --- Table tools ---
    //
    // The files are loaded HERE, by the host, and the tools can only query what
    // this loop put in. There is deliberately no `load_table` tool: see the module
    // docs. A file that fails to load is reported and the rest still load -- one
    // bad CSV is a reason to serve fewer tables, not none.
    #[cfg(any(feature = "tabular-sqlite", feature = "tabular-polars"))]
    if publish.publishes(ToolGroup::Tables) && !opts.tables.is_empty() {
        // No `TableEngine` import: `engine_for` hands back a `Box<dyn TableEngine>`,
        // and a boxed trait object resolves its own methods.
        use ai_assistant::tabular::{engine_for, is_parquet_path};

        // ONE engine for every table, chosen by the strictest requirement in the
        // set. If anything is Parquet, Polars reads all of them -- it handles CSV
        // too, so nothing is lost but the cheap path, and the binary has already
        // paid for Polars if the feature is on.
        //
        // The alternative -- one engine per file -- would mean the tools holding
        // several engines and a query being unable to JOIN across two files, which
        // is exactly the question a person asks of two spreadsheets.
        let deciding = opts
            .tables
            .iter()
            .find(|(_, path)| is_parquet_path(path))
            .or_else(|| opts.tables.first());

        match deciding.map(|(_, path)| engine_for(path)) {
            Some(Ok(mut engine)) => {
                let chosen = engine.engine_name();
                let mut loaded = 0usize;
                for (name, path) in &opts.tables {
                    match engine.load(name, path) {
                        Ok(_) => loaded += 1,
                        Err(e) => {
                            absent.push(format!("table {name:?} from {}: {e}", path.display()))
                        }
                    }
                }
                if loaded > 0 {
                    eprintln!(
                        "[mcp] {loaded} of {} table(s) loaded with the {chosen} engine",
                        opts.tables.len()
                    );
                    ai_assistant::mcp_protocol::table_tools::register_table_tools(
                        &mut server,
                        ai_assistant::mcp_protocol::table_tools::shared_boxed(engine),
                    );
                } else {
                    absent.push(
                        "table tools: every --table failed to load, so nothing is queryable"
                            .to_string(),
                    );
                }
            }
            // The interesting failure: a `.parquet` in a build without Polars. The
            // error names the feature, so the operator is not sent looking at their
            // data for a problem that is in their build.
            Some(Err(e)) => absent.push(format!("table tools: {e}")),
            None => unreachable!("the list was checked non-empty above"),
        }
    }
    #[cfg(any(feature = "tabular-sqlite", feature = "tabular-polars"))]
    if publish.publishes(ToolGroup::Tables) && opts.tables.is_empty() {
        // Not an error: serving three tools over zero tables would answer every
        // question with "no such table", which reads like a broken server.
        absent.push(
            "table tools: no --table given, so there is nothing to query (pass --table NAME=PATH)"
                .to_string(),
        );
    }
    #[cfg(not(any(feature = "tabular-sqlite", feature = "tabular-polars")))]
    absent.push("table tools: built without `tabular-sqlite` or `tabular-polars`".to_string());

    // --- Research tools ---
    //
    // Absent until V310 for a reason worth recording: the tools existed and were
    // catalogued, but nothing registered them here, so a client could read
    // `search_papers` in the docs and never find it on the wire.
    #[cfg(feature = "research")]
    if publish.publishes(ToolGroup::Research) {
        ai_assistant::mcp_protocol::research_tools::register_research_tools(&mut server);
    }
    #[cfg(not(feature = "research"))]
    absent.push("research tools: built without the `research` feature".to_string());

    // --- Event tools ---
    //
    // Wired here for the first time: the library has had `register_event_tools`
    // ready for a long time and nothing called it. Off by default — it can
    // change what the kit reacts to — so this only runs when asked.
    #[cfg(feature = "tools")]
    if publish.publishes(ToolGroup::Events) {
        let manager = ai_assistant::event_source::EventSourceManager::new();
        ai_assistant::mcp_event_tools::register_event_tools(
            &mut server,
            Arc::new(Mutex::new(manager)),
        );
    }

    // --- Container tools ---
    #[cfg(feature = "containers")]
    if publish.publishes(ToolGroup::Containers) {
        match ai_assistant::container_executor::ContainerExecutor::new(Default::default()) {
            Ok(executor) => {
                ai_assistant::mcp_docker_tools::register_mcp_docker_tools(
                    &mut server,
                    Arc::new(std::sync::RwLock::new(executor)),
                );
            }
            Err(e) => absent.push(format!(
                "containers tools: asked for, but no container runtime could be reached ({e})"
            )),
        }
    }
    #[cfg(not(feature = "containers"))]
    if publish.publishes(ToolGroup::Containers) {
        absent.push("containers tools: built without the `containers` feature".to_string());
    }

    // --- The house, when the environment says where it is ---
    if publish.publishes(ToolGroup::Home) {
        #[cfg(feature = "home-automation")]
        let opened = ai_assistant::HomeConfig::from_env()
            .ok_or("set AI_HOME_URL, and AI_HOME_TOKEN if it asks for one".to_string())
            .and_then(|config| config.open())
            .map(|house| ai_assistant::register_home_tools(&mut server, house.into()));
        #[cfg(not(feature = "home-automation"))]
        let opened: Result<(), _> = Err("built without the `home-automation` feature".to_string());
        if let Err(why) = opened {
            absent.push(format!("home tools: asked for, but {why}"));
        }
    }

    // --- Groups that need something this server cannot build ---
    //
    // Not an oversight and not laziness: each of these takes a dependency that
    // has to come from outside. The agent pool needs a response generator (an
    // LLM), and the speaker gate needs a verifier trained on someone's voice. A
    // standalone stdio server has no way to conjure either of them.
    //
    // This is the same shape as the research tools before V310: a complete
    // `register_*` that nothing could call because its dependency lived
    // somewhere else. Saying so is the point — an operator who switches one of
    // these on deserves to be told why nothing appeared, rather than being left
    // to wonder whether the switch works.
    for (group, needs) in [
        (
            ToolGroup::Agents,
            "a response generator to drive the agents",
        ),
        (ToolGroup::Voice, "a speaker verifier enrolled on a voice"),
    ] {
        if publish.publishes(group) {
            absent.push(format!(
                "{} tools: asked for, but this server cannot supply {needs}. Embed the library and register them yourself.",
                group.key()
            ));
        }
    }

    (server, absent)
}

/// Serve JSON-RPC over the given reader/writer pair.
///
/// Split out from `main` so it can be driven by a test over in-memory buffers: a stdio
/// loop that can only be exercised by launching the process is a stdio loop whose framing
/// bugs are found by users.
fn serve<R: BufRead, W: Write>(server: &McpServer, input: R, mut output: W) -> std::io::Result<()> {
    for line in input.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        // `handle_stream_message` returns None for notifications, which JSON-RPC says
        // must not be answered. Writing a frame there would put bytes on the wire the
        // client never asked for.
        if let Some(reply) = server.handle_stream_message(&line) {
            writeln!(output, "{reply}")?;
            // Flush per message. A client is blocked waiting for this reply; leaving it
            // in the buffer until the next one turns a working server into a hung one.
            output.flush()?;
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opts = match parse_args(&args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("ai_mcp_server: {e}");
            print_help();
            std::process::exit(2);
        }
    };

    let (server, absent) = build_server(&opts);

    if opts.list_tools {
        // The one place stdout is not the protocol: --list-tools is not a server run.
        let request = ai_assistant::McpRequest::new("tools/list");
        let response = server.handle_request(request);
        match serde_json::to_string_pretty(&response) {
            Ok(json) => println!("{json}"),
            Err(e) => {
                eprintln!("ai_mcp_server: could not render the tool list: {e}");
                std::process::exit(1);
            }
        }
        for note in &absent {
            eprintln!("note: {note}");
        }
        return;
    }

    for note in &absent {
        eprintln!("ai_mcp_server: {note}");
    }
    eprintln!("ai_mcp_server {VERSION} serving on stdio");

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    if let Err(e) = serve(&server, stdin.lock(), stdout.lock()) {
        eprintln!("ai_mcp_server: transport error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bare server. Deliberately registers nothing: these tests are about the
    /// **framing** — one line in, zero or one lines out — which is a property of the
    /// transport, not of which tool sets a given feature combination happens to provide.
    /// Depending on `eval` here would make the transport tests silently vanish from the
    /// builds that do not enable it.
    fn test_server() -> McpServer {
        McpServer::new(NAME, VERSION)
    }

    // The three --table tests are NOT gated: parsing an argument is the binary's
    // own job and works in every build. What it does with the result is gated, and
    // that is the test below.
    #[test]
    fn table_is_parsed_as_name_equals_path() {
        let opts = parse_args(&[
            "--table".to_string(),
            "ventas=data/ventas.csv".to_string(),
            "--table".to_string(),
            "stock=D:/x/stock.parquet".to_string(),
        ])
        .expect("valid");
        assert_eq!(opts.tables.len(), 2, "repeatable");
        assert_eq!(opts.tables[0].0, "ventas");
        assert_eq!(opts.tables[0].1, PathBuf::from("data/ventas.csv"));
        // A Windows path keeps its colon and its slashes; only the FIRST `=`
        // separates, so a filename containing one still loads.
        assert_eq!(opts.tables[1].1, PathBuf::from("D:/x/stock.parquet"));
        let odd = parse_args(&["--table".to_string(), "t=a=b.csv".to_string()]).expect("valid");
        assert_eq!(odd.tables[0].1, PathBuf::from("a=b.csv"));
    }

    #[test]
    fn a_malformed_table_argument_is_refused_rather_than_guessed() {
        // Each of these could be "helpfully" interpreted -- derive the name from
        // the filename, treat the whole thing as a path -- and every such guess
        // ends with the model querying a table the operator did not think they
        // had exposed.
        for bad in ["ventas.csv", "=ventas.csv", "ventas=", ""] {
            let err = parse_args(&["--table".to_string(), bad.to_string()])
                .expect_err(&format!("must refuse: {bad:?}"));
            assert!(err.contains("--table"), "the error names the flag: {err}");
        }
        assert!(
            parse_args(&["--table".to_string()]).is_err(),
            "--table needs a value"
        );
    }

    // Gated on the engines: without them the whole table-tools block is compiled
    // out, so `absent` never mentions the file and this asserted something no
    // build was doing. It failed at FEATURES_MIN, which has neither engine --
    // the third feature-set miss of one session, and the one CI step I had not
    // enumerated.
    #[cfg(any(feature = "tabular-sqlite", feature = "tabular-polars"))]
    #[test]
    fn a_table_that_does_not_exist_is_reported_and_does_not_stop_the_server() {
        // The rule this whole function follows: a missing dependency means fewer
        // tools, never no server. A client that gets nothing cannot tell a bad
        // path from a crash.
        let opts = Options {
            tables: vec![("nope".to_string(), PathBuf::from("no_such_file_12345.csv"))],
            ..Options::default()
        };
        let (server, absent) = build_server(&opts);
        let resp = server.handle_request(
            ai_assistant::mcp_protocol::types::McpRequest::new("ping").with_id(1u64),
        );
        assert!(resp.error.is_none(), "the server still answers");
        assert!(
            absent.iter().any(|a| a.contains("no_such_file_12345.csv")),
            "the failure must name the file: {absent:?}"
        );
    }

    #[cfg(not(any(feature = "tabular-sqlite", feature = "tabular-polars")))]
    #[test]
    fn without_an_engine_the_server_says_the_table_tools_are_absent() {
        // The other half, and the one that makes the gate above honest: a build
        // without either engine must REPORT that, not stay quiet. An operator who
        // passes --table and gets silence cannot tell a missing feature from a bug.
        let opts = Options {
            tables: vec![("t".to_string(), PathBuf::from("whatever.csv"))],
            ..Options::default()
        };
        let (_server, absent) = build_server(&opts);
        assert!(
            absent.iter().any(|a| a.contains("tabular-sqlite")),
            "the absence must name the feature that would fix it: {absent:?}"
        );
    }

    #[test]
    fn a_request_gets_exactly_one_line_back() {
        let server = test_server();
        let input = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n";
        let mut out: Vec<u8> = Vec::new();
        serve(&server, input.as_bytes(), &mut out).expect("serve");
        let text = String::from_utf8(out).expect("utf8");
        assert_eq!(text.lines().count(), 1, "got: {text}");
        assert!(text.contains("\"id\":1"), "got: {text}");
    }

    #[test]
    fn a_notification_produces_no_output_at_all() {
        // The reason this binary exists rather than a loop around `handle_message`:
        // every MCP client sends `notifications/initialized` right after `initialize`,
        // and a reply to it is a frame the client is not reading for.
        let server = test_server();
        let input = "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n";
        let mut out: Vec<u8> = Vec::new();
        serve(&server, input.as_bytes(), &mut out).expect("serve");
        assert!(out.is_empty(), "got: {}", String::from_utf8_lossy(&out));
    }

    #[test]
    fn blank_lines_between_frames_are_skipped_not_answered() {
        let server = test_server();
        let input = "\n{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}\n\n  \n";
        let mut out: Vec<u8> = Vec::new();
        serve(&server, input.as_bytes(), &mut out).expect("serve");
        let text = String::from_utf8(out).expect("utf8");
        assert_eq!(text.lines().count(), 1, "got: {text}");
    }

    #[test]
    fn a_malformed_frame_is_answered_and_the_session_continues() {
        // A parse error must not kill the loop. A client that sends one bad frame and
        // then a good one should get two replies, not a dead server.
        let server = test_server();
        let input = "{ not json\n{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n";
        let mut out: Vec<u8> = Vec::new();
        serve(&server, input.as_bytes(), &mut out).expect("serve");
        let text = String::from_utf8(out).expect("utf8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "got: {text}");
        assert!(lines[0].contains("-32700"), "got: {}", lines[0]);
        assert!(lines[1].contains("\"id\":2"), "got: {}", lines[1]);
    }

    #[test]
    fn every_reply_is_one_line_of_valid_json() {
        // The framing contract: one JSON value per line. A reply containing a raw newline
        // would split into two frames and desynchronise the peer.
        let server = test_server();
        let input = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n\
                     {\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n";
        let mut out: Vec<u8> = Vec::new();
        serve(&server, input.as_bytes(), &mut out).expect("serve");
        let text = String::from_utf8(out).expect("utf8");
        assert_eq!(text.lines().count(), 2, "got: {text}");
        for line in text.lines() {
            serde_json::from_str::<serde_json::Value>(line)
                .unwrap_or_else(|e| panic!("not a JSON frame ({e}): {line}"));
        }
    }

    #[test]
    fn an_unknown_flag_is_rejected_rather_than_absorbed() {
        assert!(parse_args(&["--nope".to_string()]).is_err());
        assert!(
            parse_args(&["--db".to_string()]).is_err(),
            "--db needs a value"
        );
        let ok = parse_args(&["--db".to_string(), "x.sqlite".to_string()]).expect("valid");
        assert_eq!(ok.db_path, PathBuf::from("x.sqlite"));
    }

    #[test]
    fn config_writes_are_off_unless_asked_for() {
        assert!(!Options::default().allow_config_writes);
        let opts = parse_args(&["--allow-config-writes".to_string()]).expect("valid");
        assert!(opts.allow_config_writes);
    }
}
