//! Reading a log of one JSON value per line, for the programs that audit them.
//! What cannot be read is told: an auditor that leaves it out says that all is
//! well about what it did not see.

use std::path::Path;

/// What a log has.
pub struct Log<T> {
    pub records: Vec<T>,
    /// The numbers of the lines that are not a record, from 1.
    pub not_records: Vec<usize>,
}

impl<T: serde::de::DeserializeOwned> Log<T> {
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self::parse(&text))
    }

    pub fn parse(text: &str) -> Self {
        let mut log = Self {
            records: Vec::new(),
            not_records: Vec::new(),
        };
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            match serde_json::from_str(line) {
                Ok(record) => log.records.push(record),
                Err(_) => log.not_records.push(n + 1),
            }
        }
        log
    }

    /// What to say about the lines left out, or none if there are none.
    pub fn left_out(&self) -> Option<String> {
        let first = self.not_records.first()?;
        Some(match self.not_records.len() {
            1 => format!("line {first} is not a record, and is not counted"),
            n => format!("{n} lines are not records, and are not counted (the first, {first})"),
        })
    }
}

/// The logs of a directory, in order. That there is no such directory is an
/// error, and not a directory without logs.
pub fn logs_in(dir: &str) -> Result<Vec<std::path::PathBuf>, String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))?;
    let mut files = Vec::new();
    for entry in entries {
        let path = entry.map_err(|e| format!("{dir}: {e}"))?.path();
        if path.extension().is_some_and(|e| e == "jsonl") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// Every record of the logs of a directory, for the commands that judge them
/// together: how many logs there are, the records, and what could not be read.
#[allow(dead_code)] // The windows judge one log at a time.
pub fn all_of<T: serde::de::DeserializeOwned>(
    dir: &str,
) -> Result<(usize, Vec<T>, Vec<String>), String> {
    let files = logs_in(dir)?;
    let (mut records, mut problems) = (Vec::new(), Vec::new());
    for path in &files {
        match Log::read(path) {
            Ok(log) => {
                let left_out = log.left_out();
                problems.extend(left_out.map(|why| format!("{}: {why}", path.display())));
                records.extend(log.records);
            }
            Err(why) => problems.push(why),
        }
    }
    Ok((files.len(), records, problems))
}

/// How the judgement of an audit ends, in words, and whether it is good. Nothing
/// to judge is not «all is well», and neither is what could not be read.
#[allow(dead_code)] // The windows judge one log at a time.
pub fn verdict(judged: usize, unread: usize, breaches: bool) -> (&'static str, bool) {
    match (judged, unread, breaches) {
        (_, _, true) => ("SLO breaches detected", false),
        (_, 1.., _) => ("part of the logs could not be read", false),
        (0, _, _) => ("there are no records, so nothing was judged", false),
        _ => ("all records within SLO targets", true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_that_is_not_a_record_is_told() {
        let log = Log::<u32>::parse("1\n\nnope\n2\n{\n");
        assert_eq!(
            (log.records.as_slice(), log.not_records.as_slice()),
            ([1, 2].as_slice(), [3, 5].as_slice())
        );
        assert!(log.left_out().unwrap().contains("the first, 3"));
        assert!(Log::<u32>::parse("1\n").left_out().is_none());
    }

    #[test]
    fn nothing_judged_is_not_all_well() {
        assert!(verdict(3, 0, false).1);
        assert!(!verdict(0, 0, false).1);
        assert!(!verdict(3, 1, false).1);
        assert!(!verdict(3, 0, true).1);
        assert!(logs_in("no/such/folder").is_err());
    }
}
