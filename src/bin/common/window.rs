//! What the windows of the auditors have in common, so that they behave the same.
#![allow(dead_code)] // Each window uses the parts it needs.

use eframe::egui;
use std::time::{Duration, Instant};

/// One colour for a dark window and another for a light one: the window takes the
/// theme of the system, and a green that reads on black does not read on white.
fn by_theme(ui: &egui::Ui, dark: [u8; 3], light: [u8; 3]) -> egui::Color32 {
    let [r, g, b] = if ui.visuals().dark_mode { dark } else { light };
    egui::Color32::from_rgb(r, g, b)
}

pub fn good(ui: &egui::Ui) -> egui::Color32 {
    by_theme(ui, [90, 200, 120], [20, 115, 50])
}

pub fn bad(ui: &egui::Ui) -> egui::Color32 {
    by_theme(ui, [235, 100, 100], [185, 30, 30])
}

pub fn warn(ui: &egui::Ui) -> egui::Color32 {
    by_theme(ui, [230, 180, 60], [140, 85, 0])
}

/// For what matters less, still readable.
pub fn quiet(ui: &egui::Ui) -> egui::Color32 {
    by_theme(ui, [150, 150, 150], [105, 105, 105])
}

/// How many rows the long lists draw.
pub const MOST_ROWS: usize = 500;

pub fn options(title: &str, size: [f32; 2]) -> eframe::NativeOptions {
    eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(title)
            .with_inner_size(size),
        ..Default::default()
    }
}

/// The path given in the command line, or `otherwise`.
pub fn path_given(n: usize, otherwise: impl Into<String>) -> String {
    std::env::args()
        .nth(n + 1)
        .unwrap_or_else(|| otherwise.into())
}

/// A path to write, as wide as `width` at most: it leaves room for the button that
/// comes after it. True when it is done: with Enter there is no need to go to the
/// button.
pub fn path_field(ui: &mut egui::Ui, label: &str, path: &mut String, width: f32) -> bool {
    ui.label(label);
    let width = width.min((ui.available_width() - 90.0).max(80.0));
    let field = ui.add(egui::TextEdit::singleline(path).desired_width(width));
    field.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter))
}

/// The line at the bottom. It goes before the central panel: egui gives that one
/// what is left, and a panel added after it is drawn over its last rows.
pub fn status_bar(ctx: &egui::Context, text: &str) {
    egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
        ui.label(text);
    });
}

/// That a list is longer than what is drawn, if it is.
pub fn says_what_is_missing(ui: &mut egui::Ui, total: usize) {
    if total > MOST_ROWS {
        ui.label(format!("The last {MOST_ROWS} of {total}."));
    }
}

/// Reading again every few seconds, if it is on.
pub struct Refresh {
    on: bool,
    last: Instant,
}

impl Default for Refresh {
    fn default() -> Self {
        Self {
            on: false,
            last: Instant::now(),
        }
    }
}

impl Refresh {
    const EVERY: Duration = Duration::from_secs(5);

    pub fn checkbox(&mut self, ui: &mut egui::Ui) {
        ui.checkbox(&mut self.on, "Auto (5 s)");
    }

    /// Whether it is time to read. The wait starts here, so a file that cannot be
    /// read is not tried again in every frame.
    pub fn is_time(&mut self, ctx: &egui::Context) -> bool {
        if !self.on {
            return false;
        }
        ctx.request_repaint_after(Duration::from_secs(1));
        let now = self.last.elapsed() >= Self::EVERY;
        if now {
            self.last = Instant::now();
        }
        now
    }
}

/// What a chain of hashes says, in words and with its colour.
pub fn chain(ui: &mut egui::Ui, events: usize, broken: Option<&str>) {
    match broken {
        Some(why) => ui.colored_label(bad(ui), format!("Chain BROKEN: {why}")),
        None if events == 0 => ui.label("The ledger is empty."),
        None => ui.colored_label(good(ui), format!("Chain OK: {events} events")),
    };
}
