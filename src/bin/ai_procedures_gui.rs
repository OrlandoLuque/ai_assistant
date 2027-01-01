//! `ai_procedures_gui` — visual auditor of what procedures learnt (V543).
//!
//! Build: cargo build --release --bin ai_procedures_gui --features "advanced-memory,gui-pro"
//! Run:   cargo run --bin ai_procedures_gui --features "advanced-memory,gui-pro"
//!
//! Read-only audit of a procedural store: the JSON file the library saves
//! with `save_procedures`, and the `.history.jsonl` beside it. Shows every
//! procedure with where it stands for each model (offered, on trial,
//! archived, and why), its previous versions with the outcomes they earned,
//! the proposals for new steps, and its whole history.
//!
//! It changes nothing. Restoring, archiving and deciding on a proposal are
//! `ai_cli procedures <restore|archive|accept|reject>`, and the window shows
//! the command for the thing you are looking at.

use ai_assistant::advanced_memory::{
    HistoryEntry, HistoryEvent, ProceduralStore, Procedure, ProposalStatus, ALL_MODELS,
};
use eframe::egui;
use std::path::PathBuf;

#[path = "common/window.rs"]
mod window;

fn main() -> eframe::Result<()> {
    let options = window::options("ai_procedures: Procedures Auditor", [1100.0, 720.0]);
    eframe::run_native(
        "ai_procedures_gui",
        options,
        Box::new(|_cc| Box::new(ProceduresAuditApp::default())),
    )
}

struct ProceduresAuditApp {
    file_input: String,
    store: Option<ProceduralStore>,
    history: Vec<HistoryEntry>,
    unreadable_history_lines: usize,
    selected: Option<String>,
    /// What the procedures of the list have in their id, name or condition.
    search: String,
    status: String,
}

impl Default for ProceduresAuditApp {
    fn default() -> Self {
        // An argument on the command line is the store to open.
        let file_input = std::env::args().nth(1).unwrap_or_else(|| {
            let mut p = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            p.push("procedures.json");
            p.display().to_string()
        });
        let mut app = Self {
            file_input,
            store: None,
            history: Vec::new(),
            unreadable_history_lines: 0,
            selected: None,
            search: String::new(),
            status: String::new(),
        };
        if PathBuf::from(&app.file_input).is_file() {
            app.reload();
        } else {
            // Say what is wrong with the path, not "press Reload": pressing
            // it would only say this (V566). Short, because the path is in
            // the field beside it and a second copy runs off the window.
            app.status = "There is no file at that path.".to_string();
        }
        app
    }
}

/// Where `p` stands for `model`, in words and with the colour that goes
/// with them. Never colour alone.
fn state_of(ui: &egui::Ui, p: &Procedure, model: &str) -> (&'static str, egui::Color32) {
    if p.is_archived_for(Some(model)) {
        ("archived", window::bad(ui))
    } else if p.is_on_trial_for(Some(model)) {
        ("on trial", window::warn(ui))
    } else if p.is_offered_for(Some(model)) {
        ("offered", window::good(ui))
    } else {
        ("not offered", window::bad(ui))
    }
}

/// "1 entry", "2 entries": a count with the noun that goes with it. The window
/// said "1 entries" until somebody looked at it (V566).
fn counted(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// A filled dot of the state's colour, drawn and not typed: the default font
/// has no "●", so the glyph came out as an empty box (V566). The word beside
/// it carries the meaning; this only helps the eye find it.
fn state_dot(ui: &mut egui::Ui, colour: egui::Color32) {
    let side = ui.text_style_height(&egui::TextStyle::Body);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(side * 0.8, side), egui::Sense::hover());
    ui.painter()
        .circle_filled(rect.center(), side * 0.28, colour);
}

/// Who a history entry is about, for a reader: the model, or "all models"
/// where the entry carries the marker for an event about the procedure.
fn about(model: &str) -> &str {
    if model == ALL_MODELS {
        "(all models)"
    } else {
        model
    }
}

/// Whether the id, the name or the condition of `p` has every word of `search`.
fn mentions(p: &Procedure, search: &str) -> bool {
    let text = format!("{} {} {}", p.id, p.name, p.condition).to_lowercase();
    let search = search.to_lowercase();
    search.split_whitespace().all(|word| text.contains(word))
}

fn models_of(p: &Procedure) -> Vec<String> {
    let mut models: std::collections::BTreeSet<String> =
        p.outcomes_by_model.keys().cloned().collect();
    models.extend(p.archived_for.keys().cloned());
    models.extend(p.on_trial_for.keys().cloned());
    models.into_iter().collect()
}

fn describe(event: &HistoryEvent) -> String {
    match event {
        HistoryEvent::Outcome {
            score,
            weight,
            source,
            context,
        } => format!("outcome {score:.2} x{weight:.2} ({source:?}) {context}"),
        HistoryEvent::Ignored { reason, score, .. } => format!("ignored {score:.2}: {reason}"),
        HistoryEvent::Used { task, fit } => {
            format!("used by an agent, fits {:.0} %: {task}", fit * 100.0)
        }
        HistoryEvent::Unproven { reason } => format!("not counted: {reason}"),
        HistoryEvent::Archived { reason, .. } => format!("ARCHIVED: {reason}"),
        HistoryEvent::Restored { reason } => format!("RESTORED: {reason}"),
        HistoryEvent::Trial { reason } => format!("ON TRIAL: {reason}"),
        HistoryEvent::TrialPassed { upper, .. } => {
            format!("TRIAL PASSED: at most {:.0} %", upper * 100.0)
        }
        HistoryEvent::Proposed {
            proposal_id,
            rationale,
        } => format!("PROPOSED {proposal_id}: {rationale}"),
        HistoryEvent::ProposalAccepted {
            proposal_id,
            version,
        } => format!("ACCEPTED {proposal_id}: version {version}"),
        HistoryEvent::ProposalRejected {
            proposal_id,
            reason,
        } => format!("REJECTED {proposal_id}: {reason}"),
        _ => "(an event this version does not know)".to_string(),
    }
}

impl eframe::App for ProceduresAuditApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                let asked = window::path_field(ui, "Store file:", &mut self.file_input, 520.0);
                if ui.button("Reload").clicked() || asked {
                    self.reload();
                }
            });
        });
        window::status_bar(ctx, &self.status);

        egui::SidePanel::left("procedures-list")
            .resizable(true)
            .default_width(300.0)
            .show(ctx, |ui| {
                let Some(store) = &self.store else {
                    ui.label("No store loaded.");
                    return;
                };
                let stats = store.statistics();
                ui.heading(format!("Procedures ({})", store.len()));
                ui.label(format!(
                    "{} archived, {} on trial, {}",
                    stats.archived_pairs,
                    stats.on_trial_pairs,
                    counted(
                        stats.pending_proposals,
                        "pending proposal",
                        "pending proposals"
                    )
                ));
                ui.horizontal(|ui| {
                    ui.label("Find:");
                    let field = egui::TextEdit::singleline(&mut self.search);
                    ui.add(field.desired_width(f32::INFINITY));
                });
                let found: Vec<&Procedure> = store
                    .all()
                    .iter()
                    .filter(|p| mentions(p, &self.search))
                    .collect();
                if found.len() < store.len() {
                    ui.label(format!("{} of {}", found.len(), store.len()));
                }
                ui.separator();
                let mut clicked = None;
                let list = egui::ScrollArea::vertical().auto_shrink([false, true]);
                list.show(ui, |ui| {
                    for p in found {
                        let pending = p
                            .proposals
                            .iter()
                            .filter(|x| x.status == ProposalStatus::Pending)
                            .count();
                        let mut label = format!("{}  v{}", p.id, p.version);
                        if !p.archived_for.is_empty() {
                            label.push_str(&format!("  [{} archived]", p.archived_for.len()));
                        }
                        if !p.on_trial_for.is_empty() {
                            label.push_str(&format!("  [{} on trial]", p.on_trial_for.len()));
                        }
                        if pending > 0 {
                            label.push_str(&format!(
                                "  [{}]",
                                counted(pending, "proposal", "proposals")
                            ));
                        }
                        let selected = self.selected.as_deref() == Some(p.id.as_str());
                        if ui.selectable_label(selected, label).clicked() {
                            clicked = Some(p.id.clone());
                        }
                    }
                });
                if clicked.is_some() {
                    self.selected = clicked;
                }
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            let Some(store) = &self.store else {
                ui.label("Give the path of a procedural store and press 'Reload'.");
                ui.label("It is the JSON file the library writes with `save_procedures`.");
                return;
            };
            let Some(p) = self.selected.as_deref().and_then(|id| store.get(id)) else {
                ui.label("Select a procedure from the list to inspect it.");
                return;
            };
            egui::ScrollArea::vertical()
                .id_source("detail")
                .show(ui, |ui| self.show_detail(ui, p));
        });
    }
}

impl ProceduresAuditApp {
    fn reload(&mut self) {
        let file = PathBuf::from(&self.file_input);
        match ProceduralStore::load_from_file(&file, usize::MAX) {
            Ok(store) => {
                let history_file = ProceduralStore::history_path_for(&file);
                match ProceduralStore::read_history_file(&history_file) {
                    Ok((entries, unreadable)) => {
                        self.history = entries;
                        self.unreadable_history_lines = unreadable;
                        self.status = format!(
                            "{}, {}",
                            counted(store.len(), "procedure", "procedures"),
                            counted(self.history.len(), "history entry", "history entries")
                        );
                    }
                    Err(_) => {
                        self.history.clear();
                        self.unreadable_history_lines = 0;
                        self.status = format!(
                            "{}, no history file beside it",
                            counted(store.len(), "procedure", "procedures")
                        );
                    }
                }
                if let Some(sel) = &self.selected {
                    if store.get(sel).is_none() {
                        self.selected = None;
                    }
                }
                // Something to read as soon as the store is open: the first
                // procedure, unless one was already chosen (V566).
                if self.selected.is_none() {
                    self.selected = store.all().first().map(|p| p.id.clone());
                }
                self.store = Some(store);
            }
            Err(e) => {
                self.store = None;
                self.history.clear();
                self.selected = None;
                self.status = format!("Cannot read {}: {e}", file.display());
            }
        }
    }

    fn show_detail(&self, ui: &mut egui::Ui, p: &Procedure) {
        ui.heading(format!("{}  (version {})", p.name, p.version));
        ui.label(format!("id: {}", p.id));
        ui.label(format!("When: {}", p.condition));
        for (i, step) in p.steps.iter().enumerate() {
            ui.label(format!("  {}. {step}", i + 1));
        }
        ui.label(format!(
            "Initial confidence {:.2}; over all models now {:.2}",
            p.prior(),
            p.confidence
        ));

        ui.separator();
        ui.strong("Where it stands, per model");
        let models = models_of(p);
        if models.is_empty() {
            ui.label("No outcomes yet: it is offered on its initial confidence.");
        }
        for m in &models {
            let (state, colour) = state_of(ui, p, m);
            let st = p.standing(Some(m));
            ui.horizontal(|ui| {
                state_dot(ui, colour);
                ui.label(format!(
                    "{m}: {state} — expects {:.0} %, at most {:.0} %, {}",
                    st.mean * 100.0,
                    st.upper * 100.0,
                    st.observations_text()
                ));
            });
            if let Some(note) = p.archived_for.get(m) {
                ui.label(format!(
                    "      archived {}: {}",
                    note.at.format("%Y-%m-%d"),
                    note.reason
                ));
                ui.monospace(format!(
                    "      ai_cli procedures restore {} --model \"{m}\" --file \"{}\"",
                    p.id, self.file_input
                ));
            }
            if let Some(note) = p.on_trial_for.get(m) {
                ui.label(format!(
                    "      on trial since {}: {}",
                    note.since.format("%Y-%m-%d"),
                    note.reason
                ));
            }
        }

        if !p.proposals.is_empty() {
            ui.separator();
            ui.strong("Proposals");
        }
        for x in &p.proposals {
            ui.label(format!(
                "{} — {:?}, by {}, {}, written against version {}",
                x.id,
                x.status,
                x.by,
                x.proposed_at.format("%Y-%m-%d"),
                x.base_version
            ));
            ui.label(format!("    why: {}", x.rationale));
            for (i, step) in x.steps.iter().enumerate() {
                ui.label(format!("    {}. {step}", i + 1));
            }
            if x.status == ProposalStatus::Pending {
                ui.monospace(format!(
                    "    ai_cli procedures accept {} --file \"{}\"",
                    x.id, self.file_input
                ));
                ui.monospace(format!(
                    "    ai_cli procedures reject {} --reason \"...\" --file \"{}\"",
                    x.id, self.file_input
                ));
            }
        }

        if !p.previous_versions.is_empty() {
            ui.separator();
            ui.strong("Previous versions");
        }
        for v in &p.previous_versions {
            ui.label(format!(
                "Version {} — replaced {} by {}; it earned {} successes and {} failures",
                v.version,
                v.replaced_at.format("%Y-%m-%d"),
                v.replaced_by,
                v.success_count,
                v.failure_count
            ));
            for (i, step) in v.steps.iter().enumerate() {
                ui.label(format!("    {}. {step}", i + 1));
            }
        }

        ui.separator();
        let mine: Vec<&HistoryEntry> = self
            .history
            .iter()
            .filter(|e| e.procedure_id == p.id)
            .collect();
        ui.strong(format!(
            "History ({}, the last one first, times in UTC)",
            counted(mine.len(), "entry", "entries")
        ));
        if self.unreadable_history_lines > 0 {
            ui.colored_label(
                window::warn(ui),
                format!(
                    "{} line(s) of the history file could not be read",
                    self.unreadable_history_lines
                ),
            );
        }
        window::says_what_is_missing(ui, mine.len());
        for e in mine.iter().rev().take(window::MOST_ROWS) {
            ui.label(format!(
                "{}  {}  {}",
                e.at.format("%Y-%m-%d %H:%M"),
                about(&e.model),
                describe(&e.event)
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_procedure_is_found_by_any_of_its_words() {
        let p: Procedure = serde_json::from_value(serde_json::json!({
            "id": "refund-7", "name": "Devolución", "condition": "the client asks for money",
            "steps": [], "success_count": 0, "failure_count": 0, "confidence": 0.5,
            "created_from": [], "tags": []
        }))
        .unwrap();
        for search in ["", "  ", "REFUND", "devolución client", "money"] {
            assert!(mentions(&p, search), "{search}");
        }
        assert!(!mentions(&p, "refund flights"));
    }
}
