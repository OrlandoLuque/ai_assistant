//! What is inside the Office files, which are archives of XML: the paragraphs of a
//! document, the slides of a presentation and the cells of a workbook.

use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::sync::LazyLock;

use anyhow::{Context, Result};
use regex::Regex;

use super::xml_helpers::{attribute, decode_entities, Tag};

type Archive<'a> = zip::ZipArchive<Cursor<&'a [u8]>>;

/// Opens an archive whose files take, in all, `most` bytes or less.
pub(super) fn open(data: &[u8], most: u64) -> Result<Archive<'_>> {
    let mut archive = zip::ZipArchive::new(Cursor::new(data))?;
    let mut size = 0u64;
    for i in 0..archive.len() {
        size = size.saturating_add(archive.by_index_raw(i)?.size());
    }
    anyhow::ensure!(
        size <= most,
        "The document takes {size} bytes when it is unpacked, and the limit is {most}"
    );
    Ok(archive)
}

/// The text of a file of an archive. One that is bigger than it says is not read whole:
/// the limit of [`open`] is on what they say.
pub(super) fn read<R: Read>(file: &mut zip::read::ZipFile<'_, R>) -> Result<String> {
    let size = file.size();
    let mut text = String::new();
    let read = file
        .take(size.saturating_add(1))
        .read_to_string(&mut text)?;
    anyhow::ensure!(read as u64 <= size, "a file is bigger than it says");
    Ok(text)
}

/// A file of the archive, or nothing if it does not have it.
fn part(archive: &mut Archive, name: &str) -> Result<Option<String>> {
    let mut file = match archive.by_name(name) {
        Ok(file) => file,
        Err(zip::result::ZipError::FileNotFound) => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let xml = read(&mut file).with_context(|| format!("{name} cannot be read"))?;
    Ok(Some(xml))
}

/// The files that are `before`, a number and `.xml`, in the order of the number.
fn numbered(archive: &mut Archive, before: &str) -> Vec<String> {
    let mut found = Vec::new();
    for i in 0..archive.len() {
        let name = archive.by_index(i).ok();
        let name = name.and_then(|file| file.name().ok().map(|name| name.to_string()));
        let Some(name) = name else { continue };
        let number = name
            .strip_prefix(before)
            .and_then(|n| n.strip_suffix(".xml"));
        if let Some(number) = number.and_then(|n| n.parse::<u32>().ok()) {
            found.push((number, name));
        }
    }
    found.sort();
    found.into_iter().map(|(_, name)| name).collect()
}

/// What a file of the archive points to.
struct Relation {
    id: String,
    kind: String,
    /// The name in the archive.
    target: String,
}

/// What `name` points to, from the file beside it that says so.
fn relations(archive: &mut Archive, name: &str) -> Result<Vec<Relation>> {
    let (folder, file) = name.rsplit_once('/').unwrap_or(("", name));
    let Some(xml) = part(archive, &format!("{folder}/_rels/{file}.rels"))? else {
        return Ok(Vec::new());
    };
    let relation = |attributes: &str| {
        let said = |name| attribute(attributes, name).map(decode_entities);
        Some(Relation {
            id: said("Id")?,
            kind: said("Type")?,
            target: from_folder(folder, &said("Target")?),
        })
    };
    let all = Tag::new("Relationship");
    let all = all
        .find_in(&xml)
        .filter_map(|(attributes, _)| relation(attributes));
    Ok(all.collect())
}

/// Where `target` is, said from `folder`.
fn from_folder(folder: &str, target: &str) -> String {
    if let Some(from_the_root) = target.strip_prefix('/') {
        return from_the_root.to_string();
    }
    let mut path: Vec<&str> = folder.split('/').collect();
    for step in target.split('/') {
        match step {
            ".." => drop(path.pop()),
            "." => {}
            step => path.push(step),
        }
    }
    path.join("/")
}

/// The files that `list` names by their relation, in the order of the list.
fn in_order(list: &[&str], relations: &[Relation]) -> Vec<String> {
    let target = |id: &&str| relations.iter().find(|r| r.id == *id);
    let found = list.iter().filter_map(target);
    found.map(|relation| relation.target.clone()).collect()
}

/// The text of a paragraph: its runs one after the other, which can be cut in the
/// middle of a word, with its tabs and its line breaks.
fn text_of(paragraph: &str) -> String {
    static PIECE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?s)<(?:\w+:)?t(?:\s[^>/]*)?>(.*?)</(?:\w+:)?t>|<(?:\w+:)?(tab|br|cr)(?:\s[^>]*)?/?>",
        )
        .expect("valid regex")
    });
    let mut text = String::new();
    for piece in PIECE.captures_iter(paragraph) {
        match (piece.get(1), piece.get(2)) {
            (Some(run), _) => text.push_str(&decode_entities(run.as_str())),
            (_, Some(mark)) if mark.as_str() == "tab" => text.push('\t'),
            _ => text.push('\n'),
        }
    }
    text.trim().to_string()
}

// ── Documents ──────────────────────────────────────────────────────────────

/// A paragraph of a document.
#[derive(Debug, PartialEq)]
pub(super) struct Paragraph {
    pub text: String,
    /// From 1 on in a heading, and 0 in the rest.
    pub level: u8,
}

pub(super) fn paragraphs(data: &[u8], most: u64) -> Result<Vec<Paragraph>> {
    let mut archive = open(data, most)?;
    let document = part(&mut archive, "word/document.xml")?;
    let document = document.context("it has no word/document.xml")?;
    let styles = part(&mut archive, "word/styles.xml")?.unwrap_or_default();
    let headings = heading_styles(&styles);

    let (properties, style) = (Tag::new("pPr"), Tag::new("pStyle"));
    let mut found = Vec::new();
    for (_, paragraph) in Tag::new("p").find_in(&document) {
        // Its tab stops are there too, and they are not tabs of the text
        let about = properties.find_in(paragraph).next();
        let about = about.map_or("", |(_, about)| about);
        let text = text_of(&paragraph.replacen(about, "", usize::from(!about.is_empty())));
        if text.is_empty() {
            continue;
        }
        let style = style.find_in(about).next();
        let style = style.and_then(|(attributes, _)| attribute(attributes, "w:val"));
        let level = style.and_then(|style| headings.get(style).copied());
        let level = outline_level(about).or(level).unwrap_or(0);
        found.push(Paragraph { text, level });
    }
    Ok(found)
}

/// The level that is written in the properties of a style or of a paragraph.
fn outline_level(properties: &str) -> Option<u8> {
    let level = Tag::new("outlineLvl");
    let (attributes, _) = level.find_in(properties).next()?;
    let level: u8 = attribute(attributes, "w:val")?.parse().ok()?;
    // They count from 0, and 9 is for the text that is not a heading
    (level < 9).then_some(level + 1)
}

/// The level of each style of heading. Its name is in English whatever the language of
/// the program was, and its identifier is not.
fn heading_styles(styles: &str) -> HashMap<String, u8> {
    let name = Tag::new("name");
    let level = |style: &str| {
        let (attributes, _) = name.find_in(style).next()?;
        let name = attribute(attributes, "w:val")?.to_lowercase();
        match name.strip_prefix("heading ") {
            Some(number) => number.parse().ok(),
            None if name == "title" => Some(1),
            None => outline_level(style),
        }
    };
    let mut found = HashMap::new();
    for (attributes, style) in Tag::new("style").find_in(styles) {
        if let (Some(id), Some(level)) = (attribute(attributes, "w:styleId"), level(style)) {
            found.insert(id.to_string(), level);
        }
    }
    found
}

// ── Presentations ──────────────────────────────────────────────────────────

/// A slide, with a line for each paragraph.
#[derive(Debug, PartialEq)]
pub(super) struct Slide {
    pub title: Option<String>,
    pub text: String,
    /// What whoever speaks has written for it.
    pub notes: String,
}

pub(super) fn slides(data: &[u8], most: u64) -> Result<Vec<Slide>> {
    let mut archive = open(data, most)?;
    let list = part(&mut archive, "ppt/presentation.xml")?.unwrap_or_default();
    let slide = Tag::new("sldId");
    let ids = slide.find_in(&list);
    let ids: Vec<&str> = ids.filter_map(|(a, _)| attribute(a, "r:id")).collect();
    let mut names = in_order(&ids, &relations(&mut archive, "ppt/presentation.xml")?);
    if names.is_empty() {
        names = numbered(&mut archive, "ppt/slides/slide");
    }

    let mut found = Vec::new();
    for name in names {
        let Some(xml) = part(&mut archive, &name)? else {
            continue;
        };
        let notes = relations(&mut archive, &name)?;
        let notes = notes.iter().find(|r| r.kind.ends_with("/notesSlide"));
        let notes = match notes {
            Some(notes) => part(&mut archive, &notes.target)?.unwrap_or_default(),
            None => String::new(),
        };
        let text = lines_of(&xml);
        found.push(Slide {
            title: title_of(&xml).or_else(|| text.first().cloned()),
            text: text.join("\n"),
            notes: lines_of(&notes).join("\n"),
        });
    }
    Ok(found)
}

/// The paragraphs of a slide that say something, without its number.
fn lines_of(slide: &str) -> Vec<String> {
    static NUMBER: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r#"(?s)<a:fld\s[^>]*type="slidenum"[^>]*>.*?</a:fld>"#).expect("valid regex")
    });
    let slide = NUMBER.replace_all(slide, "");
    let paragraph = Tag::new("p");
    let lines = paragraph.find_in(&slide).map(|(_, p)| text_of(p));
    lines.filter(|line| !line.is_empty()).collect()
}

/// What is written in the shape that is the title.
fn title_of(slide: &str) -> Option<String> {
    let (shape, placeholder) = (Tag::new("sp"), Tag::new("ph"));
    let is_title = |shape: &str| {
        let kind = placeholder.find_in(shape).next();
        let kind = kind.and_then(|(attributes, _)| attribute(attributes, "type"));
        matches!(kind, Some("title" | "ctrTitle"))
    };
    let mut shapes = shape.find_in(slide);
    let (_, title) = shapes.find(|(_, shape)| is_title(shape))?;
    Some(lines_of(title).join(" ")).filter(|title| !title.is_empty())
}

// ── Workbooks ──────────────────────────────────────────────────────────────

/// A sheet of a workbook. All its rows have the same columns; the rows and the
/// columns with nothing in them are left out.
#[derive(Debug, PartialEq)]
pub(super) struct Sheet {
    pub name: String,
    pub rows: Vec<Vec<String>>,
}

pub(super) fn sheets(data: &[u8], most: u64) -> Result<Vec<Sheet>> {
    let mut archive = open(data, most)?;
    let workbook = part(&mut archive, "xl/workbook.xml")?.unwrap_or_default();
    let targets = relations(&mut archive, "xl/workbook.xml")?;
    let mut names = Vec::new();
    for (attributes, _) in Tag::new("sheet").find_in(&workbook) {
        let id = attribute(attributes, "r:id").unwrap_or("");
        if let Some(target) = in_order(&[id], &targets).pop() {
            let name = attribute(attributes, "name").unwrap_or("");
            names.push((decode_entities(name), target));
        }
    }
    if names.is_empty() {
        let files = numbered(&mut archive, "xl/worksheets/sheet").into_iter();
        let files = files.enumerate();
        names = files
            .map(|(i, file)| (format!("Sheet {}", i + 1), file))
            .collect();
    }

    let strings = part(&mut archive, "xl/sharedStrings.xml")?.unwrap_or_default();
    let styles = part(&mut archive, "xl/styles.xml")?.unwrap_or_default();
    let properties = Tag::new("workbookPr");
    let properties = properties.find_in(&workbook).next();
    let from_1904 = properties.and_then(|(attributes, _)| attribute(attributes, "date1904"));
    let cells = Cells {
        strings: Tag::new("si")
            .find_in(&strings)
            .map(|(_, s)| string_of(s))
            .collect(),
        dates: date_styles(&styles),
        from_1904: matches!(from_1904, Some("1" | "true")),
    };

    let mut found = Vec::new();
    for (name, file) in names {
        // A sheet can be a chart, which has no cells
        if let Some(xml) = part(&mut archive, &file)? {
            let rows = cells
                .rows(&xml)
                .with_context(|| format!("in the sheet {name}"))?;
            found.push(Sheet { name, rows });
        }
    }
    Ok(found)
}

/// A text of a cell, which can come in several pieces. How it is pronounced, which can
/// go with it, is not part of it.
fn string_of(xml: &str) -> String {
    static SPOKEN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?s)<(?:\w+:)?rPh[\s>].*?</(?:\w+:)?rPh>").expect("valid regex")
    });
    static PIECE: LazyLock<Tag> = LazyLock::new(|| Tag::new("t"));
    let xml = SPOKEN.replace_all(xml, "");
    PIECE
        .find_in(&xml)
        .map(|(_, piece)| decode_entities(piece))
        .collect()
}

/// What a style shows of a number that is a moment.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Moment {
    day: bool,
    hour: bool,
}

/// For each style of cell, what it shows if it is of a moment.
fn date_styles(styles: &str) -> Vec<Option<Moment>> {
    let mut formats = HashMap::new();
    let format = Tag::new("numFmt");
    for (attributes, _) in format.find_in(styles) {
        if let (Some(id), Some(code)) = (
            attribute(attributes, "numFmtId"),
            attribute(attributes, "formatCode"),
        ) {
            formats.insert(id, moment_in(&decode_entities(code)));
        }
    }
    // These have no code: every program knows them
    let known = |id: &str| {
        let (day, hour) = match id.parse::<u32>().ok()? {
            14..=17 => (true, false),
            18..=21 | 45..=47 => (false, true),
            22 => (true, true),
            _ => return None,
        };
        Some(Moment { day, hour })
    };
    let cells = Tag::new("cellXfs");
    let cells = cells.find_in(styles).next().map_or("", |(_, cells)| cells);
    let style = Tag::new("xf");
    let format = style.find_in(cells).map(|(attributes, _)| {
        let id = attribute(attributes, "numFmtId")?;
        formats.get(id).copied().unwrap_or_else(|| known(id))
    });
    format.collect()
}

/// What a code such as `dd/mm/yyyy hh:mm` shows.
fn moment_in(code: &str) -> Option<Moment> {
    static WRITTEN: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#""[^"]*"|\\.|\[[^\]]*\]"#).expect("valid regex"));
    // `[h]` are hours that go on after 24, and other brackets are colours
    let counted = ["[h", "[m", "[s"]
        .iter()
        .any(|b| code.to_lowercase().contains(b));
    let code = WRITTEN.replace_all(code, "").to_lowercase();
    let hour = counted || code.contains(['h', 's']);
    let day = code.contains(['y', 'd']) || (code.contains('m') && !hour);
    (day || hour).then_some(Moment { day, hour })
}

/// The moment that a number of a sheet is: the days since the first one.
fn moment_text(number: f64, moment: Moment, from_1904: bool) -> Option<String> {
    let seconds = (number * 86_400.0).round();
    if !(0.0..1e13).contains(&seconds) {
        return None;
    }
    let seconds = seconds as i64;
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    let clock = |s: i64| format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60);
    if !moment.day {
        return Some(clock(seconds));
    }
    // They count a 29th of February of 1900 that there was not
    let first = match (from_1904, days) {
        (true, _) => (1904, 1, 1),
        (false, 61..) => (1899, 12, 30),
        (false, 1..=59) => (1899, 12, 31),
        _ => return None,
    };
    let first = chrono::NaiveDate::from_ymd_opt(first.0, first.1, first.2)?;
    let day = first.checked_add_days(chrono::Days::new(days as u64))?;
    Some(match moment.hour {
        true => format!("{day} {}", clock(rest)),
        false => day.to_string(),
    })
}

/// What is needed to read the cells of a workbook.
struct Cells {
    strings: Vec<String>,
    dates: Vec<Option<Moment>>,
    from_1904: bool,
}

impl Cells {
    fn rows(&self, sheet: &str) -> Result<Vec<Vec<String>>> {
        let (row, cell, value) = (Tag::new("row"), Tag::new("c"), Tag::new("v"));
        let mut rows = Vec::new();
        for (_, row) in row.find_in(sheet) {
            let mut cells = Vec::new();
            for (attributes, inside) in cell.find_in(row) {
                // One that does not say its column is after the last
                let next = cells.last().map_or(0, |(column, _)| column + 1);
                let column = attribute(attributes, "r").and_then(column_of);
                let value = value.find_in(inside).next().map_or("", |(_, v)| v);
                let text = self.text(attributes, value, inside)?;
                cells.push((column.unwrap_or(next), text));
            }
            cells.retain(|(_, text)| !text.is_empty());
            if !cells.is_empty() {
                rows.push(cells);
            }
        }
        let mut used: Vec<usize> = rows.iter().flatten().map(|(column, _)| *column).collect();
        used.sort_unstable();
        used.dedup();
        let whole = |cells: Vec<(usize, String)>| {
            let mut row = vec![String::new(); used.len()];
            for (column, text) in cells {
                if let Ok(place) = used.binary_search(&column) {
                    row[place] = text;
                }
            }
            row
        };
        Ok(rows.into_iter().map(whole).collect())
    }

    fn text(&self, attributes: &str, value: &str, inside: &str) -> Result<String> {
        let text = decode_entities(value);
        Ok(match attribute(attributes, "t") {
            Some("s") => {
                let at = value.trim().parse::<usize>().ok();
                let string = at.and_then(|at| self.strings.get(at));
                let string = string.with_context(|| format!("there is no text {value:?}"))?;
                string.clone()
            }
            Some("inlineStr") => string_of(inside),
            Some("b") => if value.trim() == "1" { "TRUE" } else { "FALSE" }.to_string(),
            // An error, the text of a formula or a date that is written
            Some("e" | "str" | "d") => text,
            _ => {
                let style = attribute(attributes, "s").unwrap_or("0").parse::<usize>();
                let moment = style.ok().and_then(|style| *self.dates.get(style)?);
                let number = text.trim().parse::<f64>().ok();
                let shown = moment.zip(number);
                let shown = shown.and_then(|(m, n)| moment_text(n, m, self.from_1904));
                shown.unwrap_or(text)
            }
        })
    }
}

/// The column of a cell, from 0: `C7` is in the 2.
fn column_of(cell: &str) -> Option<usize> {
    let letters = cell.trim_end_matches(|c: char| c.is_ascii_digit());
    if letters.is_empty() || letters.len() > 3 {
        return None;
    }
    let mut column = 0;
    for letter in letters.chars() {
        let letter = letter.to_ascii_uppercase();
        if !letter.is_ascii_uppercase() {
            return None;
        }
        column = column * 26 + (letter as usize - 'A' as usize + 1);
    }
    Some(column - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// An archive with these files.
    fn archive(files: &[(&str, &str)]) -> Vec<u8> {
        let mut archive = zip::write::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, content) in files {
            let options = zip::write::SimpleFileOptions::default();
            archive.start_file(*name, options).unwrap();
            archive.write_all(content.as_bytes()).unwrap();
        }
        archive.finish().unwrap().into_inner()
    }

    /// The relations of a file: the identifier, the kind and where.
    fn rels(all: &[(&str, &str, &str)]) -> String {
        let one = |(id, kind, target): &(&str, &str, &str)| {
            format!(r#"<Relationship Id="{id}" Type="http://x/{kind}" Target="{target}"/>"#)
        };
        let all: String = all.iter().map(one).collect();
        format!("<Relationships>{all}</Relationships>")
    }

    const STRINGS: &str = r#"<sst><si><t>Name</t></si>
        <si><r><t>Jo</t></r><r><rPr><b/></rPr><t>hn</t></r><rPh sb="0" eb="1"><t>no</t></rPh></si>
        <si><t xml:space="preserve">Tea &amp;
 cakes</t></si><si><t/></si><si><t>Last</t></si></sst>"#;
    const STYLES: &str = r#"<styleSheet><numFmts>
        <numFmt numFmtId="164" formatCode="dd/mm/yyyy\ hh:mm"/>
        <numFmt numFmtId="165" formatCode="0.0&quot; days&quot;"/><numFmt numFmtId="166" formatCode="[h]:mm"/>
        </numFmts><cellStyleXfs><xf numFmtId="14"/></cellStyleXfs>
        <cellXfs><xf numFmtId="0"/><xf numFmtId="14" fontId="0"/><xf numFmtId="164"/>
        <xf numFmtId="165"/><xf numFmtId="166"></xf></cellXfs></styleSheet>"#;

    fn workbook(sheet: &str) -> Vec<u8> {
        let sheet = format!(
            r#"<worksheet><cols><col min="1"/></cols><sheetData>{sheet}</sheetData></worksheet>"#
        );
        archive(&[
            (
                "xl/workbook.xml",
                r#"<workbook><sheets><sheet name="Sales &amp; co" sheetId="2" r:id="rId7"/>
                <sheet name="Empty" sheetId="1" r:id="rId3"/></sheets></workbook>"#,
            ),
            (
                "xl/_rels/workbook.xml.rels",
                &rels(&[
                    ("rId3", "worksheet", "worksheets/sheet1.xml"),
                    ("rId7", "worksheet", "/xl/worksheets/sheet2.xml"),
                ]),
            ),
            ("xl/worksheets/sheet1.xml", "<worksheet/>"),
            ("xl/worksheets/sheet2.xml", &sheet),
            ("xl/sharedStrings.xml", STRINGS),
            ("xl/styles.xml", STYLES),
        ])
    }

    #[test]
    fn a_cell_has_its_text_and_is_in_its_column() {
        let data = workbook(
            r#"<row r="1"><c r="A1" s="1" t="s"><v>0</v></c><c r="B1" s="2"/><c r="D1" t="s"><v>2</v></c></row>
            <row r="2"><c r="A2" t="s"><v>1</v></c><c r="C2" s="1"/><c r="D2"><v>42.5</v></c></row>
            <row r="3" ht="15"/>
            <row r="4"><c r="D4" t="inlineStr"><is><t>in line</t></is></c><c r="AA4" t="s"><v>4</v></c></row>
            <row r="5"><c r="A5" t="b"><v>1</v></c><c r="D5" t="e"><v>#DIV/0!</v></c>
            <c r="AA5" t="str"><f>A1</f><v>a &lt; b</v></c></row>"#,
        );
        let sheets = sheets(&data, u64::MAX).unwrap();
        assert_eq!(sheets[0].name, "Sales & co");
        assert_eq!(
            sheets[0].rows,
            [
                ["Name", "Tea &\n cakes", ""],
                ["John", "42.5", ""],
                ["", "in line", "Last"],
                ["TRUE", "#DIV/0!", "a < b"],
            ]
        );
        assert_eq!(
            (sheets[1].name.as_str(), sheets[1].rows.len()),
            ("Empty", 0)
        );
    }

    #[test]
    fn a_date_is_a_date_and_not_the_number_that_keeps_it() {
        let cell = |style: usize, number: &str| {
            let cell = format!(r#"<row><c s="{style}"><v>{number}</v></c></row>"#);
            sheets(&workbook(&cell), u64::MAX).unwrap()[0].rows[0][0].clone()
        };
        assert_eq!(cell(0, "45291"), "45291");
        assert_eq!(cell(1, "45291"), "2023-12-31");
        assert_eq!(cell(1, "1"), "1900-01-01");
        assert_eq!(cell(1, "61"), "1900-03-01");
        // That day there was not
        assert_eq!(cell(1, "60"), "60");
        assert_eq!(cell(2, "45291.75"), "2023-12-31 18:00:00");
        assert_eq!(cell(3, "45291"), "45291");
        assert_eq!(cell(4, "1.25"), "30:00:00");
        assert_eq!(cell(1, "-3"), "-3");
        let day = Moment {
            day: true,
            hour: false,
        };
        assert_eq!(moment_text(0.0, day, true).unwrap(), "1904-01-01");
        assert_eq!(moment_in("General"), None);
        assert_eq!(moment_in("#,##0.00 [Red]"), None);
        assert_eq!(moment_in("mmm-yy"), Some(day));
    }

    #[test]
    fn a_text_that_is_not_in_the_workbook_is_an_error() {
        let data = workbook(r#"<row><c t="s"><v>99</v></c></row>"#);
        let why = format!("{:#}", sheets(&data, u64::MAX).unwrap_err());
        assert!(why.contains("Sales & co") && why.contains("99"), "{why}");
        assert!(sheets(b"nothing of this", u64::MAX).is_err());
    }

    #[test]
    fn without_the_list_the_sheets_go_by_their_number() {
        let sheet = |n: u32| format!("<sheetData><row><c><v>{n}</v></c></row></sheetData>");
        let (two, ten) = (sheet(2), sheet(10));
        let data = archive(&[
            ("xl/worksheets/sheet10.xml", &ten),
            ("xl/worksheets/sheet2.xml", &two),
        ]);
        let sheets = sheets(&data, u64::MAX).unwrap();
        assert_eq!(
            (sheets[0].name.as_str(), &sheets[0].rows[0][0][..]),
            ("Sheet 1", "2")
        );
        assert_eq!(
            (sheets[1].name.as_str(), &sheets[1].rows[0][0][..]),
            ("Sheet 2", "10")
        );
    }

    #[test]
    fn the_slides_go_in_their_order_with_their_own_title_and_notes() {
        let shape = |kind: &str, paragraphs: &str| {
            format!("<p:sp><p:nvPr>{kind}</p:nvPr><p:txBody>{paragraphs}</p:txBody></p:sp>")
        };
        let body = shape(
            "",
            "<a:p><a:r><a:t>Wa</a:t></a:r><a:r><a:t>ter &amp; ice</a:t></a:r></a:p>",
        );
        let title = r#"<p:ph type="title"/>"#;
        let title = shape(title, "<a:p><a:r><a:t>The sea</a:t></a:r></a:p>");
        let number = r#"<a:p><a:fld id="{1}" type="slidenum"><a:t>7</a:t></a:fld></a:p>"#;
        let first = format!("<p:sld>{body}{title}{}</p:sld>", shape("", number));
        let second = shape("", "<a:p/><a:p><a:r><a:t>One</a:t></a:r><a:br><a:rPr/></a:br><a:r><a:t>two</a:t></a:r></a:p>");
        let notes = format!(
            "<p:notes>{}{}</p:notes>",
            shape("", "<a:p><a:t>Smile</a:t></a:p>"),
            shape("", number)
        );
        let files = [
            ("ppt/slides/slide1.xml", second.as_str()),
            ("ppt/slides/slide2.xml", &first),
            ("ppt/notesSlides/notesSlide1.xml", &notes),
            (
                "ppt/slides/_rels/slide2.xml.rels",
                &rels(&[("rId1", "notesSlide", "../notesSlides/notesSlide1.xml")]),
            ),
            (
                "ppt/presentation.xml",
                r#"<p:sldIdLst><p:sldId id="256" r:id="rId9"/><p:sldId id="257" r:id="rId8"/></p:sldIdLst>"#,
            ),
            (
                "ppt/_rels/presentation.xml.rels",
                &rels(&[
                    ("rId8", "slide", "slides/slide1.xml"),
                    ("rId9", "slide", "slides/slide2.xml"),
                ]),
            ),
        ];
        let sea = Slide {
            title: Some("The sea".to_string()),
            text: "Water & ice\nThe sea".to_string(),
            notes: "Smile".to_string(),
        };
        let one = Slide {
            title: Some("One\ntwo".to_string()),
            text: "One\ntwo".to_string(),
            notes: String::new(),
        };
        assert_eq!(slides(&archive(&files), u64::MAX).unwrap(), [sea, one]);
        // Without the list, by the number of the file
        let found = slides(&archive(&files[..4]), u64::MAX).unwrap();
        assert_eq!(found[1].title.as_deref(), Some("The sea"));
    }

    #[test]
    fn a_heading_is_known_by_its_style_in_any_language() {
        let document = r#"<w:document><w:body>
            <w:p><w:pPr><w:pStyle w:val="Ttulo2"/></w:pPr><w:r><w:t>Una sección</w:t></w:r></w:p>
            <w:p w:rsidR="00A1"/>
            <w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr>
            <w:r><w:t xml:space="preserve">Tom </w:t></w:r><w:r><w:t>&amp; co</w:t><w:tab/><w:t>&lt;5&gt;</w:t></w:r></w:p>
            <w:p><w:pPr><w:outlineLvl w:val="0"/></w:pPr><w:r><w:t>By hand</w:t></w:r></w:p>
            <w:p><w:pPr><w:pStyle w:val="Normal"/></w:pPr><w:r><w:t>End</w:t></w:r></w:p>
            </w:body></w:document>"#;
        let styles = r#"<w:styles><w:style w:type="paragraph" w:styleId="Ttulo2"><w:name w:val="heading 2"/></w:style>
            <w:style w:styleId="Normal"><w:name w:val="Normal"/></w:style></w:styles>"#;
        let data = archive(&[("word/document.xml", document), ("word/styles.xml", styles)]);
        let found = paragraphs(&data, u64::MAX).unwrap();
        let found: Vec<_> = found.iter().map(|p| (p.level, p.text.as_str())).collect();
        assert_eq!(
            found,
            [
                (2, "Una sección"),
                (0, "Tom & co\t<5>"),
                (1, "By hand"),
                (0, "End")
            ]
        );
        assert!(paragraphs(&archive(&[("other.xml", "")]), u64::MAX).is_err());
    }

    #[test]
    fn a_column_is_said_with_letters() {
        for (cell, column) in [("A1", 0), ("Z9", 25), ("AA10", 26), ("XFD1", 16_383)] {
            assert_eq!(column_of(cell), Some(column), "{cell}");
        }
        assert_eq!(column_of("12"), None);
        assert_eq!(column_of("$A$1"), None);
    }

    #[test]
    fn a_small_file_that_takes_too_much_is_refused() {
        let text = " ".repeat(200_000);
        let data = archive(&[("word/document.xml", &text)]);
        assert!(data.len() < 2_000);
        assert!(paragraphs(&data, 200_000).unwrap().is_empty());
        let why = paragraphs(&data, 199_999).unwrap_err().to_string();
        assert!(why.contains("200000"), "{why}");

        // One that says that it is smaller: the size is in the two headers
        let says = 200_000u32.to_le_bytes();
        let mut lies = data.clone();
        for at in 0..lies.len() - 4 {
            if lies[at..at + 4] == says {
                lies[at..at + 4].copy_from_slice(&10u32.to_le_bytes());
            }
        }
        assert_ne!(lies, data);
        assert!(paragraphs(&lies, 1_000).is_err());
    }
}
