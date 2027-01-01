//! `ai_logs_gui` — Distributed log viewer with egui GUI.
//!
//! Build: cargo build --release --bin ai_logs_gui --features gui-logs
//! Run:   cargo run --bin ai_logs_gui --features gui-logs

use ai_assistant::distributed_log::{
    DistributedLogEntry, LogFollower, LogLevel, LogReader, TraceSummary,
};
use eframe::egui;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[path = "common/window.rs"]
mod window;

/// How often a log is looked at while it is followed.
const EVERY: Duration = Duration::from_secs(1);

fn main() -> eframe::Result<()> {
    eframe::run_native(
        "ai_logs_gui",
        window::options("ai_logs: Distributed Log Viewer", [1200.0, 800.0]),
        Box::new(|_cc| Box::new(LogViewerApp::default())),
    )
}

// ============================================================================
// Application state
// ============================================================================

struct LogViewerApp {
    /// Source path (file or directory).
    source_path: String,
    /// Available traces.
    traces: Vec<TraceSummary>,
    /// Currently selected trace ID.
    selected_trace: Option<String>,
    /// Log entries for the selected trace.
    entries: Vec<DistributedLogEntry>,
    /// All entries (unfiltered).
    all_entries: Vec<DistributedLogEntry>,
    /// Filter settings.
    filter: LogFilter,
    /// What is being followed, in live mode.
    following: Option<LogFollower>,
    /// Auto-scroll to bottom.
    auto_scroll: bool,
    /// Status message.
    status: String,
    /// Last refresh time.
    last_refresh: Instant,
    /// Expanded entry index (for detail view).
    expanded_entry: Option<usize>,
}

struct LogFilter {
    min_level: LogLevel,
    node_filter: String,
    search_text: String,
}

impl Default for LogViewerApp {
    fn default() -> Self {
        let mut app = Self {
            source_path: window::path_given(0, "./logs"),
            traces: Vec::new(),
            selected_trace: None,
            entries: Vec::new(),
            all_entries: Vec::new(),
            filter: LogFilter {
                min_level: LogLevel::Trace,
                node_filter: String::new(),
                search_text: String::new(),
            },
            following: None,
            auto_scroll: true,
            status: String::new(),
            last_refresh: Instant::now(),
            expanded_entry: None,
        };
        app.load_source(false);
        app
    }
}

impl eframe::App for LogViewerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.following.is_some() {
            if self.last_refresh.elapsed() >= EVERY {
                self.poll_new_entries();
                self.last_refresh = Instant::now();
            }
            ctx.request_repaint_after(EVERY);
        }

        // Top bar
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                let done = window::path_field(ui, "Source:", &mut self.source_path, 520.0);
                if ui.button("Load").clicked() || done {
                    self.load_source(self.following.is_some());
                }
                ui.separator();
                let mut live = self.following.is_some();
                if ui.checkbox(&mut live, "Live").changed() {
                    if live {
                        self.load_source(true);
                    } else {
                        self.following = None;
                    }
                }
            });
        });
        window::status_bar(ctx, &self.status);

        // Left panel: trace list
        egui::SidePanel::left("traces_panel")
            .default_width(300.0)
            .show(ctx, |ui| {
                ui.heading("Traces");
                ui.separator();

                let list = egui::ScrollArea::vertical().auto_shrink([false, true]);
                list.show(ui, |ui| {
                    let traces_snapshot: Vec<(String, usize, usize)> = self
                        .traces
                        .iter()
                        .map(|t| (t.trace_id.clone(), t.entry_count, t.nodes.len()))
                        .collect();

                    for (trace_id, entry_count, node_count) in &traces_snapshot {
                        let selected = self.selected_trace.as_deref() == Some(trace_id.as_str());
                        let label = format!(
                            "{}\n  entries: {} | nodes: {}",
                            truncate_str(trace_id, 36),
                            entry_count,
                            node_count,
                        );

                        if ui.selectable_label(selected, &label).clicked() {
                            self.selected_trace = Some(trace_id.clone());
                            self.expanded_entry = None;
                            self.apply_trace_filter();
                        }
                    }
                });
            });

        // Bottom panel: filters
        egui::TopBottomPanel::bottom("filter_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("Level:");
                egui::ComboBox::from_id_source("level_filter")
                    .selected_text(format!("{}", self.filter.min_level))
                    .show_ui(ui, |ui| {
                        for level in &[
                            LogLevel::Trace,
                            LogLevel::Debug,
                            LogLevel::Info,
                            LogLevel::Warn,
                            LogLevel::Error,
                        ] {
                            if ui
                                .selectable_value(
                                    &mut self.filter.min_level,
                                    *level,
                                    format!("{}", level),
                                )
                                .clicked()
                            {
                                self.apply_trace_filter();
                            }
                        }
                    });

                ui.separator();
                ui.label("Node:");
                let node = egui::TextEdit::singleline(&mut self.filter.node_filter);
                if ui.add(node.desired_width(160.0)).changed() {
                    self.apply_trace_filter();
                }

                ui.separator();
                ui.label("Search:");
                let search = egui::TextEdit::singleline(&mut self.filter.search_text);
                if ui.add(search.desired_width(240.0)).changed() {
                    self.apply_trace_filter();
                }

                ui.separator();
                ui.checkbox(&mut self.auto_scroll, "Auto-scroll");
            });
        });

        // Central panel: log entries
        egui::CentralPanel::default().show(ctx, |ui| {
            let Some(trace) = &self.selected_trace else {
                ui.centered_and_justified(|ui| {
                    ui.label("Select a trace from the left panel");
                });
                return;
            };
            ui.heading(format!("Trace: {trace}"));
            if self.entries.is_empty() {
                ui.label("No entry of this trace passes the filters below.");
                return;
            }
            ui.label(format!("Entries: {}", self.entries.len()));
            ui.separator();

            let scroll = egui::ScrollArea::both()
                .auto_shrink([false; 2])
                .stick_to_bottom(self.auto_scroll);

            scroll.show(ui, |ui| {
                for (i, entry) in self.entries.iter().enumerate() {
                    let color = level_color(ui, entry.level);
                    let text = format!(
                        "[{}] {} | {} | {} | {}",
                        format_ts(entry.timestamp_ms),
                        entry.level,
                        entry.node_id,
                        entry.operation,
                        entry.message,
                    );

                    let label = egui::Label::new(egui::RichText::new(text).color(color));
                    let response = ui
                        .add(label.wrap(false).sense(egui::Sense::click()))
                        .on_hover_cursor(egui::CursorIcon::PointingHand);

                    // Click to expand
                    if response.clicked() {
                        self.expanded_entry = if self.expanded_entry == Some(i) {
                            None
                        } else {
                            Some(i)
                        };
                    }

                    // Show details if expanded
                    if self.expanded_entry == Some(i) {
                        ui.indent("detail", |ui| {
                            ui.label(format!("  Trace:  {}", entry.trace_id));
                            ui.label(format!("  Span:   {}", entry.span_id));
                            if let Some(ref parent) = entry.parent_span_id {
                                ui.label(format!("  Parent: {}", parent));
                            }
                            if let Some(dur) = entry.duration_ms {
                                ui.label(format!("  Duration: {}ms", dur));
                            }
                            if !entry.attributes.is_empty() {
                                ui.label("  Attributes:");
                                for (k, v) in &entry.attributes {
                                    ui.label(format!("    {}: {}", k, v));
                                }
                            }
                        });
                    }
                }
            });
        });
    }
}

// ============================================================================
// App methods
// ============================================================================

impl LogViewerApp {
    /// Read the source from its start, and follow it from there if it is live. The
    /// trace that was open stays open if it is still there.
    fn load_source(&mut self, live: bool) {
        self.following = None;
        self.all_entries.clear();
        self.traces.clear();
        self.expanded_entry = None;
        let source = PathBuf::from(&self.source_path);
        let read = if live {
            LogFollower::from_start(&source).map(|mut follower| {
                let read = follower.next_entries();
                self.following = Some(follower);
                read
            })
        } else {
            LogReader::read(&source)
        };
        match read {
            Ok(read) => {
                self.all_entries = read.entries;
                self.traces = LogReader::summarize(&self.all_entries);
                self.status = format!(
                    "Traces: {}. Entries: {}.",
                    self.traces.len(),
                    self.all_entries.len()
                );
                self.say(&read.problems);
            }
            Err(e) => self.status = format!("{}: {e}", self.source_path),
        }
        let open = self.selected_trace.take();
        self.selected_trace = open.filter(|id| self.traces.iter().any(|t| t.trace_id == *id));
        self.apply_trace_filter();
    }

    /// Add to the status what could not be read.
    fn say(&mut self, problems: &[String]) {
        for problem in problems {
            self.status += " ";
            self.status += problem;
        }
    }

    fn apply_trace_filter(&mut self) {
        let Some(ref trace_id) = self.selected_trace else {
            self.entries.clear();
            return;
        };

        self.entries = self
            .all_entries
            .iter()
            .filter(|e| {
                e.trace_id == *trace_id
                    && e.level >= self.filter.min_level
                    && (self.filter.node_filter.is_empty()
                        || e.node_id.contains(&self.filter.node_filter))
                    && (self.filter.search_text.is_empty()
                        || e.message
                            .to_lowercase()
                            .contains(&self.filter.search_text.to_lowercase())
                        || e.operation
                            .to_lowercase()
                            .contains(&self.filter.search_text.to_lowercase()))
            })
            .cloned()
            .collect();
    }

    fn poll_new_entries(&mut self) {
        let Some(follower) = &mut self.following else {
            return;
        };
        let new = follower.next_entries();
        if new.entries.is_empty() && new.problems.is_empty() {
            return;
        }
        self.status = format!("New entries: {}.", new.entries.len());
        self.say(&new.problems);
        self.all_entries.extend(new.entries);
        self.traces = LogReader::summarize(&self.all_entries);
        self.apply_trace_filter();
    }
}

// ============================================================================
// Helpers
// ============================================================================

/// The colour of a level, readable on a light window and on a dark one.
fn level_color(ui: &egui::Ui, level: LogLevel) -> egui::Color32 {
    match level {
        LogLevel::Error => window::bad(ui),
        LogLevel::Warn => window::warn(ui),
        LogLevel::Debug | LogLevel::Trace => window::quiet(ui),
        _ => ui.visuals().text_color(),
    }
}

fn format_ts(ms: u64) -> String {
    let secs = ms / 1000;
    let millis = ms % 1000;
    let hours = (secs / 3600) % 24;
    let mins = (secs / 60) % 60;
    let s = secs % 60;
    format!("{:02}:{:02}:{:02}.{:03}", hours, mins, s, millis)
}

fn truncate_str(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        format!("{}...", ai_assistant::text_util::truncate_str(s, max - 3))
    }
}
