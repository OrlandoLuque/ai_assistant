//! `ai_acp_audit_gui` — visual auditor for ACP SLO log files.
//!
//! Build: cargo build --release --bin ai_acp_audit_gui --features gui-acp
//! Run:   cargo run --bin ai_acp_audit_gui --features gui-acp
//!
//! Read-only audit of JSONL log files written by `ai_acp serve`.
//! Shows: list of log files, per-record table, SLO summary panel,
//! per-session aggregates. What keeps records has a program to look at them.

#![cfg(feature = "gui-acp")]

use ai_assistant::acp::SloRecord;
use eframe::egui;
use std::path::{Path, PathBuf};

#[path = "common/json_lines.rs"]
mod json_lines;
#[path = "common/window.rs"]
mod window;

const SLO_HANDSHAKE_MS: u64 = 200;
const SLO_FIRST_CHUNK_MS: u64 = 1000;
const SLO_MIN_CHUNKS_PER_SEC: f64 = 30.0;

fn main() -> eframe::Result<()> {
    eframe::run_native(
        "ai_acp_audit_gui",
        window::options("ai_acp_audit: ACP SLO Auditor", [1100.0, 720.0]),
        Box::new(|_cc| Box::new(AuditApp::default())),
    )
}

struct AuditApp {
    dir_input: String,
    files: Vec<PathBuf>,
    selected: Option<PathBuf>,
    records: Vec<SloRecord>,
    /// What is wrong with the selected log.
    problem: Option<String>,
    status: String,
}

impl Default for AuditApp {
    fn default() -> Self {
        let mut p = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        p.push(".ai_assistant");
        p.push("acp_logs");
        let mut app = Self {
            dir_input: window::path_given(0, p.display().to_string()),
            files: Vec::new(),
            selected: None,
            records: Vec::new(),
            problem: None,
            status: String::new(),
        };
        app.reload();
        app
    }
}

impl eframe::App for AuditApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                let done = window::path_field(ui, "Log dir:", &mut self.dir_input, 520.0);
                if ui.button("Reload").clicked() || done {
                    self.reload();
                }
            });
        });
        window::status_bar(ctx, &self.status);
        egui::SidePanel::left("files")
            .default_width(360.0)
            .show(ctx, |ui| {
                ui.heading("Log files");
                let list = egui::ScrollArea::vertical().auto_shrink([false, true]);
                list.show(ui, |ui| {
                    let mut clicked = None;
                    for f in &self.files {
                        let label = f.file_name().unwrap_or_default().to_string_lossy();
                        let selected = self.selected.as_ref() == Some(f);
                        if ui.selectable_label(selected, label).clicked() {
                            clicked = Some(f.clone());
                        }
                    }
                    if let Some(f) = clicked {
                        self.select(&f);
                    }
                });
            });
        egui::CentralPanel::default().show(ctx, |ui| {
            if self.selected.is_none() {
                ui.label("Select a log file from the left panel.");
                return;
            }
            if let Some(problem) = &self.problem {
                ui.colored_label(window::bad(ui), problem);
                ui.separator();
            }
            if self.records.is_empty() {
                ui.label("There are no records in this file.");
                return;
            }
            self.summary_panel(ui);
            ui.separator();
            self.records_table(ui);
        });
    }
}

impl AuditApp {
    /// Read the directory again, and the selected log, or the last one if there is
    /// none.
    fn reload(&mut self) {
        self.files.clear();
        self.records.clear();
        self.problem = None;
        let selected = self.selected.take();
        match json_lines::logs_in(&self.dir_input) {
            Ok(files) => {
                self.status = format!("Log files: {}", files.len());
                self.files = files;
            }
            Err(e) => self.status = e,
        }
        let again = selected.filter(|f| self.files.contains(f));
        if let Some(f) = again.or_else(|| self.files.last().cloned()) {
            self.select(&f);
        }
    }

    fn select(&mut self, path: &Path) {
        self.selected = Some(path.to_path_buf());
        (self.records, self.problem) = match json_lines::Log::read(path) {
            Ok(log) => {
                let left_out = log.left_out();
                (log.records, left_out)
            }
            Err(e) => (Vec::new(), Some(e)),
        };
    }

    fn summary_panel(&self, ui: &mut egui::Ui) {
        let mut handshakes = 0usize;
        let mut h_breach = 0usize;
        let mut prompts = 0usize;
        let mut p_breach = 0usize;
        let mut first_chunks = 0usize;
        let mut fc_breach = 0usize;
        for r in &self.records {
            match r.kind.as_str() {
                "handshake" => {
                    handshakes += 1;
                    if r.elapsed_ms > SLO_HANDSHAKE_MS {
                        h_breach += 1;
                    }
                }
                "prompt" => {
                    prompts += 1;
                    if r.chunks > 0 && r.chunks_per_sec < SLO_MIN_CHUNKS_PER_SEC {
                        p_breach += 1;
                    }
                }
                "first_chunk" => {
                    first_chunks += 1;
                    if r.elapsed_ms > SLO_FIRST_CHUNK_MS {
                        fc_breach += 1;
                    }
                }
                _ => {}
            }
        }
        ui.heading("SLO summary");
        egui::Grid::new("summary").striped(true).show(ui, |ui| {
            ui.label("Handshakes");
            ui.label(format!(
                "{} (>{}ms breach: {})",
                handshakes, SLO_HANDSHAKE_MS, h_breach
            ));
            ui.end_row();
            ui.label("Prompts");
            ui.label(format!(
                "{} (<{:.0} chunks/s breach: {})",
                prompts, SLO_MIN_CHUNKS_PER_SEC, p_breach
            ));
            ui.end_row();
            ui.label("First-chunk records");
            ui.label(format!(
                "{} (>{}ms breach: {})",
                first_chunks, SLO_FIRST_CHUNK_MS, fc_breach
            ));
            ui.end_row();
            let any_breach = h_breach > 0 || p_breach > 0 || fc_breach > 0;
            ui.label("Status");
            if any_breach {
                ui.colored_label(window::bad(ui), "BREACH");
            } else if self.problem.is_some() {
                ui.colored_label(window::warn(ui), "OK in what could be read");
            } else {
                ui.colored_label(window::good(ui), "OK");
            }
            ui.end_row();
        });
    }

    fn records_table(&self, ui: &mut egui::Ui) {
        ui.heading("Records");
        egui::ScrollArea::both().show(ui, |ui| {
            egui::Grid::new("records").striped(true).show(ui, |ui| {
                ui.strong("kind");
                ui.strong("session");
                ui.strong("elapsed_ms");
                ui.strong("chunks");
                ui.strong("chunks/s");
                ui.end_row();
                for r in &self.records {
                    let breach = match r.kind.as_str() {
                        "handshake" => r.elapsed_ms > SLO_HANDSHAKE_MS,
                        "first_chunk" => r.elapsed_ms > SLO_FIRST_CHUNK_MS,
                        "prompt" => r.chunks > 0 && r.chunks_per_sec < SLO_MIN_CHUNKS_PER_SEC,
                        _ => false,
                    };
                    let color = if breach {
                        window::bad(ui)
                    } else {
                        ui.style().visuals.text_color()
                    };
                    ui.colored_label(color, &r.kind);
                    ui.label(r.session_id.as_deref().unwrap_or("-"));
                    ui.label(r.elapsed_ms.to_string());
                    ui.label(r.chunks.to_string());
                    ui.label(format!("{:.1}", r.chunks_per_sec));
                    ui.end_row();
                }
            });
        });
    }
}
