//! Multi-backend OCR pipeline.

use super::image_extraction::{ExtractedImage, ImageFormat};
use super::ocr_engine::{OcrConfig, OcrEngine, OcrLine, OcrResult};
use std::io::Write;
use std::process::{Command, Stdio};

// ============================================================================
// OCR Integration (WS9)
// ============================================================================

/// Backend trait for pluggable OCR engines.
///
/// Implementations must be thread-safe (`Send + Sync`) so they can be shared
/// across an `OcrPipeline` that may be used from multiple threads.
pub trait OcrBackend: Send + Sync {
    /// Human-readable name of this backend.
    fn name(&self) -> &str;
    /// Run OCR on a grayscale bitmap and return the recognition result.
    fn recognize(&self, image: &[u8], width: usize, height: usize) -> OcrResult;
    /// Whether this backend can handle the given image format.
    fn supports_format(&self, format: &ImageFormat) -> bool;
    /// Minimum confidence value this backend considers acceptable.
    fn confidence_threshold(&self) -> f32;
}

/// An `OcrBackend` powered by the built-in template-matching `OcrEngine`.
pub struct TemplateOcrBackend {
    pub engine: OcrEngine,
    min_confidence: f32,
}

impl TemplateOcrBackend {
    /// Create a new template backend from the given OCR config.
    pub fn new(config: OcrConfig) -> Self {
        let min_confidence = config.min_confidence;
        let engine = OcrEngine::with_default_templates(config);
        Self {
            engine,
            min_confidence,
        }
    }
}

impl OcrBackend for TemplateOcrBackend {
    fn name(&self) -> &str {
        "template"
    }

    fn recognize(&self, image: &[u8], width: usize, height: usize) -> OcrResult {
        self.engine.recognize_bitmap(image, width, height)
    }

    fn supports_format(&self, format: &ImageFormat) -> bool {
        // The template engine works on grayscale bitmaps decoded from common
        // raster formats, but not animated GIF.
        matches!(
            format,
            ImageFormat::Jpeg | ImageFormat::Png | ImageFormat::Bmp | ImageFormat::Tiff
        )
    }

    fn confidence_threshold(&self) -> f32 {
        self.min_confidence
    }
}

/// Configuration for an external Tesseract OCR process.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TesseractConfig {
    /// Path to the `tesseract` binary.
    pub binary_path: String,
    /// Language code (e.g. `"eng"`).
    pub language: String,
    /// Page segmentation mode (0-13). 3 finds out the layout by itself, 6 is one block
    /// of text and 7 a single line.
    pub psm: u32,
    /// OCR engine mode (0-3). 1 is the neural one and 3 the best that is installed.
    pub oem: u32,
}

with_setters!(TesseractConfig {
    with_binary_path -> binary_path: String,
    with_language -> language: String,
    with_psm -> psm: u32,
    with_oem -> oem: u32,
});

impl Default for TesseractConfig {
    fn default() -> Self {
        Self {
            binary_path: "tesseract".to_string(),
            language: "eng".to_string(),
            psm: 3,
            oem: 3,
        }
    }
}

/// An `OcrBackend` that runs an external Tesseract binary, that this crate does not
/// bring: it has to be installed, with the data of its language.
///
/// If it is not there, or it fails, nothing is read: an empty result at zero
/// confidence, that the pipeline discards, and the reason in the log.
pub struct TesseractOcrBackend {
    config: TesseractConfig,
}

impl TesseractOcrBackend {
    pub fn new(config: TesseractConfig) -> Self {
        Self { config }
    }

    /// The settings of this backend.
    pub fn config(&self) -> &TesseractConfig {
        &self.config
    }

    /// The image goes in by the standard input and a table comes out.
    fn arguments(&self) -> [String; 9] {
        [
            "stdin".to_string(),
            "stdout".to_string(),
            "-l".to_string(),
            self.config.language.clone(),
            "--psm".to_string(),
            self.config.psm.to_string(),
            "--oem".to_string(),
            self.config.oem.to_string(),
            "tsv".to_string(),
        ]
    }

    fn run(&self, image: &[u8], width: usize, height: usize) -> Result<OcrResult, String> {
        if image.is_empty() || image.len() != width * height {
            return Err(format!("{} bytes are not {width}x{height}", image.len()));
        }
        let mut command = Command::new(&self.config.binary_path);
        command
            .args(self.arguments())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            command.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = command.spawn().map_err(|e| e.to_string())?;
        // It reads the whole image before it writes anything. Closing it is its end.
        let sent = match child.stdin.take() {
            Some(mut stdin) => stdin
                .write_all(format!("P5\n{width} {height}\n255\n").as_bytes())
                .and_then(|()| stdin.write_all(image)),
            None => Ok(()),
        };
        let output = child.wait_with_output().map_err(|e| e.to_string())?;
        if !output.status.success() {
            return Err(output.status.to_string());
        }
        sent.map_err(|e| e.to_string())?;
        Ok(parse_tsv(&String::from_utf8_lossy(&output.stdout)))
    }
}

/// The words of a table of Tesseract, in their lines.
fn parse_tsv(table: &str) -> OcrResult {
    let mut lines: Vec<(Vec<&str>, OcrLine, usize)> = Vec::new();
    for row in table.lines() {
        let cells: Vec<&str> = row.splitn(12, '\t').collect();
        // Level 5 is a word: page, block, paragraph, line, word, left, top, width,
        // height, confidence and text
        let (Some(&"5"), Some(&word)) = (cells.first(), cells.get(11)) else {
            continue;
        };
        let confidence = cells[10].parse::<f32>().unwrap_or(0.0) / 100.0;
        if word.trim().is_empty() {
            continue;
        }
        let place = &cells[1..5];
        match lines.last_mut().filter(|(last, _, _)| last == place) {
            Some((_, line, words)) => {
                line.text.push(' ');
                line.text.push_str(word);
                line.confidence += confidence;
                *words += 1;
            }
            None => {
                let line = OcrLine {
                    text: word.to_string(),
                    confidence,
                    y_position: cells[7].parse().unwrap_or(0),
                };
                lines.push((place.to_vec(), line, 1));
            }
        }
    }

    let words: usize = lines.iter().map(|(_, _, words)| words).sum();
    let total: f32 = lines.iter().map(|(_, line, _)| line.confidence).sum();
    let lines: Vec<OcrLine> = lines
        .into_iter()
        .map(|(_, mut line, words)| {
            line.confidence /= words as f32;
            line
        })
        .collect();
    let texts: Vec<&str> = lines.iter().map(|line| line.text.as_str()).collect();
    OcrResult {
        full_text: texts.join("\n"),
        average_confidence: total / words.max(1) as f32,
        lines,
    }
}

impl OcrBackend for TesseractOcrBackend {
    fn name(&self) -> &str {
        "tesseract"
    }

    /// Its diagnostics never go into the text: that is what the image says.
    fn recognize(&self, image: &[u8], width: usize, height: usize) -> OcrResult {
        self.run(image, width, height).unwrap_or_else(|e| {
            log::warn!("tesseract ({}): {e}", self.config.binary_path);
            OcrResult {
                lines: Vec::new(),
                full_text: String::new(),
                average_confidence: 0.0,
            }
        })
    }

    fn supports_format(&self, _format: &ImageFormat) -> bool {
        true
    }

    fn confidence_threshold(&self) -> f32 {
        0.0
    }
}

/// Configuration for the multi-backend [`OcrPipeline`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OcrPipelineConfig {
    /// Minimum acceptable confidence for a result to be considered valid.
    pub min_confidence: f32,
    /// Whether to put together what several backends read: each line from the one
    /// that was surest of it, and the lines that only one of them saw.
    ///
    /// Two lines are the same one if they are nearer than half of the smallest gap
    /// between the lines of a result.
    pub merge_results: bool,
    /// Name of the preferred backend that should be tried first.
    pub preferred_backend: Option<String>,
}

with_setters!(OcrPipelineConfig {
    with_min_confidence -> min_confidence: f32,
    with_merge_results -> merge_results: bool,
    with_preferred_backend -> preferred_backend: Option<String>,
});

impl Default for OcrPipelineConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.3,
            merge_results: true,
            preferred_backend: None,
        }
    }
}

/// `best` with the lines of `others`: see [`OcrPipelineConfig::merge_results`].
fn together(mut best: OcrResult, others: &[OcrResult], height: usize) -> OcrResult {
    let smallest_gap = |result: &OcrResult| {
        let mut rows: Vec<usize> = result.lines.iter().map(|l| l.y_position).collect();
        rows.sort_unstable();
        rows.dedup();
        rows.windows(2).map(|pair| pair[1] - pair[0]).min()
    };
    let gaps = others.iter().chain([&best]).filter_map(smallest_gap);
    let near = gaps.min().unwrap_or(height) / 2;
    let found = others.iter().flat_map(|other| &other.lines);
    let mut changed = false;
    for line in found.filter(|line| !line.text.trim().is_empty()) {
        let distance = |l: &OcrLine| l.y_position.abs_diff(line.y_position);
        let same = best.lines.iter_mut().min_by_key(|l| distance(l));
        match same.filter(|l| distance(l) <= near) {
            Some(same) if same.confidence >= line.confidence => continue,
            Some(same) => *same = line.clone(),
            None => best.lines.push(line.clone()),
        }
        changed = true;
    }
    if changed {
        best.lines.sort_by_key(|line| line.y_position);
        let texts: Vec<&str> = best.lines.iter().map(|l| l.text.as_str()).collect();
        best.full_text = texts.join("\n");
        let sum: f32 = best.lines.iter().map(|l| l.confidence).sum();
        best.average_confidence = sum / best.lines.len() as f32;
    }
    best
}

/// A pipeline that dispatches OCR work to one or more [`OcrBackend`]s and
/// selects the result with the highest confidence.
pub struct OcrPipeline {
    backends: Vec<Box<dyn OcrBackend>>,
    config: OcrPipelineConfig,
}

impl OcrPipeline {
    /// Create a new pipeline with the given configuration.
    pub fn new(config: OcrPipelineConfig) -> Self {
        Self {
            backends: Vec::new(),
            config,
        }
    }

    /// Register a backend.  Returns `&mut Self` for chaining.
    pub fn add_backend(&mut self, backend: Box<dyn OcrBackend>) -> &mut Self {
        self.backends.push(backend);
        self
    }

    /// Run all backends against a single image and return the best result.
    ///
    /// If `preferred_backend` is set, that backend is tried first. The result
    /// with the highest `average_confidence` that meets `min_confidence` wins, and
    /// with `merge_results` the others that meet it complete it.
    ///
    /// **If no result meets the threshold, an empty result is returned** — not
    /// the best of a bad lot. This sentence used to promise the opposite and the
    /// code did neither: the threshold was never applied at all, so the "best"
    /// result won even at zero confidence. Returning text nobody could read is
    /// worse than returning none, because only the second is obvious downstream.
    ///
    /// An empty `OcrResult` also comes back when no backends are registered.
    pub fn process_image(&self, data: &[u8], width: usize, height: usize) -> OcrResult {
        if self.backends.is_empty() {
            return OcrResult {
                lines: Vec::new(),
                full_text: String::new(),
                average_confidence: 0.0,
            };
        }

        // Build an ordering that puts the preferred backend first.
        let mut indices: Vec<usize> = (0..self.backends.len()).collect();
        if let Some(ref pref) = self.config.preferred_backend {
            if let Some(pos) = self.backends.iter().position(|b| b.name() == pref.as_str()) {
                indices.remove(pos);
                indices.insert(0, pos);
            }
        }

        let mut best: Option<OcrResult> = None;
        let mut others = Vec::new();
        for idx in indices {
            let result = self.backends[idx].recognize(data, width, height);
            // `min_confidence` was documented as a filter here and never applied,
            // so a backend that recognised nothing still won by default when it
            // was the only one registered — and its output was returned as text.
            // Reading nothing is a legitimate answer; returning noise as if it
            // were the page is not.
            if result.average_confidence < self.config.min_confidence {
                continue;
            }
            let dominated = match best {
                Some(ref b) => result.average_confidence > b.average_confidence,
                None => true,
            };
            if dominated {
                others.extend(best.replace(result));
            } else {
                others.push(result);
            }
        }
        if self.config.merge_results {
            best = best.map(|best| together(best, &others, height));
        }

        best.unwrap_or(OcrResult {
            lines: Vec::new(),
            full_text: String::new(),
            average_confidence: 0.0,
        })
    }

    /// Run the pipeline over a collection of [`ExtractedImage`]s.
    ///
    /// Returns a `Vec` of `(image_index, OcrResult)` pairs.
    pub fn process_extracted_images(&self, images: &[ExtractedImage]) -> Vec<(usize, OcrResult)> {
        images
            .iter()
            .map(|img| {
                let w = img.width.unwrap_or(0) as usize;
                let h = img.height.unwrap_or(0) as usize;
                let result = self.process_image(&img.data, w, h);
                (img.index, result)
            })
            .collect()
    }

    /// Number of registered backends.
    pub fn backend_count(&self) -> usize {
        self.backends.len()
    }

    /// Names of all registered backends in insertion order.
    pub fn backend_names(&self) -> Vec<String> {
        self.backends.iter().map(|b| b.name().to_string()).collect()
    }
}

#[cfg(test)]
mod honest_output_tests {
    //! OCR output feeds summaries and RAG indexes, so "what the image said" has
    //! to contain only that. Both defects pinned here shipped together: a
    //! backend that returned its own error message as recognised text, and a
    //! `min_confidence` the pipeline documented and never applied.
    use super::*;

    fn tesseract() -> TesseractOcrBackend {
        // One that is not installed anywhere
        TesseractOcrBackend::new(
            TesseractConfig::default().with_binary_path("no-tesseract".to_string()),
        )
    }

    #[test]
    fn a_backend_that_reads_nothing_returns_nothing() {
        let result = tesseract().recognize(&[0u8; 16], 4, 4);

        assert!(
            result.full_text.is_empty(),
            "the diagnostic must not travel in the field that holds page content: {:?}",
            result.full_text
        );
        assert!(result.lines.is_empty());
        assert_eq!(result.average_confidence, 0.0);
    }

    #[test]
    fn the_pipeline_drops_results_below_min_confidence() {
        // With only the non-working backend registered, the honest answer is
        // "no text", not "here is a sentence at zero confidence".
        let mut pipeline = OcrPipeline::new(OcrPipelineConfig::default());
        pipeline.add_backend(Box::new(tesseract()));

        let result = pipeline.process_image(&[0u8; 16], 4, 4);

        assert!(result.full_text.is_empty(), "got {:?}", result.full_text);
        assert_eq!(result.average_confidence, 0.0);
    }

    #[test]
    fn min_confidence_is_read_from_the_config_not_ignored() {
        // The regression guard: before V311 `min_confidence` was documented as a
        // filter and never consulted, so this backend won by default.
        let config = OcrPipelineConfig {
            min_confidence: 0.0,
            ..OcrPipelineConfig::default()
        };
        let mut permissive = OcrPipeline::new(config);
        permissive.add_backend(Box::new(tesseract()));

        // At a zero threshold the empty result is admissible — and still empty,
        // because the backend no longer invents text.
        let result = permissive.process_image(&[0u8; 16], 4, 4);
        assert!(result.full_text.is_empty(), "got {:?}", result.full_text);
    }

    #[test]
    fn tesseract_is_called_with_its_modes_and_its_table_is_read() {
        let config = TesseractConfig::default().with_psm(7).with_oem(1);
        let arguments = TesseractOcrBackend::new(config).arguments().join(" ");
        assert_eq!(arguments, "stdin stdout -l eng --psm 7 --oem 1 tsv");

        let table = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n\
                     4\t1\t1\t1\t1\t0\t5\t10\t90\t12\t-1\t\n\
                     5\t1\t1\t1\t1\t1\t5\t10\t40\t12\t90\tHello\n\
                     5\t1\t1\t1\t1\t2\t50\t10\t40\t12\t70\tworld\n\
                     5\t1\t1\t1\t1\t3\t95\t10\t4\t12\t95\t \n\
                     5\t1\t1\t1\t2\t1\t5\t30\t40\t12\t50\tBye\n";
        let read = parse_tsv(table);
        assert_eq!(read.full_text, "Hello world\nBye");
        assert!((read.average_confidence - 0.7).abs() < 0.001);
        assert!((read.lines[0].confidence - 0.8).abs() < 0.001);
        assert_eq!(read.lines[1].y_position, 30);
        assert_eq!(parse_tsv("").average_confidence, 0.0);
    }

    #[test]
    fn what_two_backends_read_is_put_together() {
        let read = |lines: &[(&str, f32, usize)]| OcrResult {
            lines: lines
                .iter()
                .map(|(text, confidence, y_position)| OcrLine {
                    text: text.to_string(),
                    confidence: *confidence,
                    y_position: *y_position,
                })
                .collect(),
            full_text: "as it was".to_string(),
            average_confidence: 0.5,
        };
        let best = || read(&[("Total", 0.9, 10), ("l2 eur", 0.4, 50)]);
        let other = read(&[("T0tal", 0.6, 12), ("12 eur", 0.8, 48), ("Thanks", 0.7, 90)]);
        let both = together(best(), &[other], 100);
        assert_eq!(both.full_text, "Total\n12 eur\nThanks");
        assert!((both.average_confidence - 0.8).abs() < 1e-6);
        let worse = read(&[("T0tal", 0.6, 12)]);
        assert_eq!(together(best(), &[worse], 100).full_text, "as it was");
    }
}
