//! `ai_local_infer_audit_gui` — visual auditor for local-inference SLO logs.
//!
//! Build: cargo build --release --bin ai_local_infer_audit_gui --features gui-local-inference
//! Run:   cargo run --bin ai_local_infer_audit_gui --features gui-local-inference
//!
//! Read-only audit of JSONL log files written by `ai_local_infer`.
//! Shows: list of log files, per-record table, SLO summary panel.
//! What keeps records has a program to look at them.

#![cfg(feature = "gui-local-inference")]

use ai_assistant::local_inference::SloRecord;
use eframe::egui;
use std::path::{Path, PathBuf};

#[path = "common/json_lines.rs"]
mod json_lines;
#[path = "common/window.rs"]
mod window;

const SLO_LOAD_MS: u64 = 30_000;
const SLO_FIRST_CHUNK_MS: u64 = 1_000;
const SLO_MIN_TPS: f64 = 5.0;

fn main() -> eframe::Result<()> {
    eframe::run_native(
        "ai_local_infer_audit_gui",
        window::options(
            "ai_local_infer_audit: Local Inference SLO Auditor",
            [1100.0, 720.0],
        ),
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
        p.push("local_infer_logs");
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
        let mut load_breach = 0usize;
        let mut first_breach = 0usize;
        let mut tps_breach = 0usize;
        let mut legacy = 0usize;
        for r in &self.records {
            if r.load_ms > SLO_LOAD_MS {
                load_breach += 1;
            }
            if r.first_chunk_ms > SLO_FIRST_CHUNK_MS {
                first_breach += 1;
            }
            // V334: contra la velocidad de GENERACION. Un registro anterior a
            // la separacion no trae el dato, y no traerlo no es incumplir.
            if r.predates_phase_split() {
                legacy += 1;
            } else if r.generated_tokens > 0 && r.generation_tokens_per_sec < SLO_MIN_TPS {
                tps_breach += 1;
            }
        }
        ui.heading("SLO summary");
        egui::Grid::new("summary").striped(true).show(ui, |ui| {
            ui.label("Records");
            ui.label(self.records.len().to_string());
            ui.end_row();
            ui.label("load_ms breaches");
            ui.label(format!("{} (>{}ms)", load_breach, SLO_LOAD_MS));
            ui.end_row();
            ui.label("first_chunk_ms breaches");
            ui.label(format!("{} (>{}ms)", first_breach, SLO_FIRST_CHUNK_MS));
            ui.end_row();
            ui.label("generation tok/s breaches");
            ui.label(format!("{} (<{:.1})", tps_breach, SLO_MIN_TPS));
            ui.end_row();
            if legacy > 0 {
                ui.label("without generation rate");
                ui.label(format!("{legacy} (older records, not evaluated)"));
                ui.end_row();
            }
            let any_breach = load_breach + first_breach + tps_breach > 0;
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
                ui.strong("backend");
                ui.strong("load_ms");
                ui.strong("first_chunk_ms");
                ui.strong("total_ms");
                ui.strong("gen_tok");
                ui.strong("pp t/s");
                ui.strong("tg t/s");
                ui.strong("gpu used/req");
                ui.end_row();
                for r in &self.records {
                    let load_breach = r.load_ms > SLO_LOAD_MS;
                    let first_breach = r.first_chunk_ms > SLO_FIRST_CHUNK_MS;
                    let legacy = r.predates_phase_split();
                    let tps_breach = !legacy
                        && r.generated_tokens > 0
                        && r.generation_tokens_per_sec < SLO_MIN_TPS;
                    let normal = ui.style().visuals.text_color();
                    let red = window::bad(ui);

                    ui.label(&r.backend);
                    ui.colored_label(
                        if load_breach { red } else { normal },
                        r.load_ms.to_string(),
                    );
                    ui.colored_label(
                        if first_breach { red } else { normal },
                        r.first_chunk_ms.to_string(),
                    );
                    ui.label(r.total_ms.to_string());
                    ui.label(r.generated_tokens.to_string());
                    // Un guion, no un 0.0: "no lo midio" y "midio cero" son
                    // afirmaciones distintas y no deben pintarse igual.
                    let cell = |v: f64| {
                        if legacy {
                            "--".to_string()
                        } else {
                            format!("{v:.1}")
                        }
                    };
                    ui.label(cell(r.prompt_tokens_per_sec));
                    ui.colored_label(
                        if tps_breach { red } else { normal },
                        cell(r.generation_tokens_per_sec),
                    );
                    ui.label(format!(
                        "{}/{}",
                        r.n_gpu_layers_used, r.n_gpu_layers_requested
                    ));
                    ui.end_row();
                }
            });
        });
    }
}
