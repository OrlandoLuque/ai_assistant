//! What an agent changes in a git repository, with a way back.
//!
//! [`GitCheckpoints`] notes how the folder is before the agent starts and after each
//! iteration, as commits that it makes without touching the files, the index or the
//! hooks of the repository. If the agent ends well its work stays as
//! [`GitRollbackConfig`] says; if not, the folder goes back to how it was and the last
//! state of the agent is kept apart, never deleted.
//!
//! What git ignores is not noted and does not go back. Neither does what the agent does
//! outside the repository.

use crate::tool_safety::{GitRollbackConfig, GitRollbackMode};
use std::path::{Path, PathBuf};

/// The way back of a task. See the [module](self).
#[derive(Debug)]
pub struct GitCheckpoints {
    root: PathBuf,
    config: GitRollbackConfig,
    task: String,
    /// Of its branch or its tags.
    name: String,
    /// Where `HEAD` was.
    head: String,
    /// The folder before the agent. It is `head`, except with a stash.
    start: String,
    /// After each iteration that changed something.
    points: Vec<String>,
    /// How many tags there have been: the number of the next one.
    tagged: usize,
}

impl GitCheckpoints {
    /// Notes how the repository of `dir` is now.
    ///
    /// Only [`GitRollbackMode::Stash`] takes a folder with changes that are not in a
    /// commit: with the others they would end up in the commits of the agent, and that is
    /// an error. So is [`GitRollbackMode::Worktree`]: the tools of an agent work in the
    /// folder they are given, and nothing here moves them to another.
    pub fn start(
        dir: impl AsRef<Path>,
        config: GitRollbackConfig,
        task: &str,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        if config.mode == GitRollbackMode::Worktree {
            return Err(
                "the Worktree mode is not available: the tools of the agent work in the \
                 folder they are given and not in another one"
                    .to_string(),
            );
        }
        let root = PathBuf::from(run(dir, &["rev-parse", "--show-toplevel"], None)?);
        let head = run(&root, &["rev-parse", "--verify", "HEAD^{commit}"], None)
            .map_err(|e| format!("there is no commit to go back to: {e}"))?;
        let tag = crate::unique_name::tag_at(crate::unique_name::now_nanos());
        let mut this = Self {
            name: format!("{}{tag}", config.branch_prefix),
            task: first_line(task),
            start: head.clone(),
            head,
            root,
            config,
            points: Vec::new(),
            tagged: 0,
        };
        this.git(&["check-ref-format", "--branch", &this.name])
            .map_err(|e| format!("branch_prefix does not give a name for a branch: {e}"))?;
        if this.config.mode == GitRollbackMode::Stash {
            let tree = this.tree()?;
            this.start = this.stash(&tree, "before")?;
        } else if !this.git(&["status", "--porcelain"])?.is_empty() {
            return Err(format!(
                "{} has changes that are not in a commit: make one before, or use the \
                 Stash mode",
                this.root.display()
            ));
        }
        Ok(this)
    }

    /// Notes how the folder is, if something has changed. `true` if it has.
    ///
    /// With a stash there is one level, the start: it notes nothing.
    pub fn checkpoint(&mut self, what: &str) -> Result<bool, String> {
        if self.config.mode == GitRollbackMode::Stash {
            return Ok(false);
        }
        let last = self.points.last().unwrap_or(&self.start).clone();
        let tree = self.tree()?;
        if tree == self.tree_of(&last)? {
            return Ok(false);
        }
        if self.config.mode == GitRollbackMode::Commit {
            self.expect_head(&last)?;
        }
        let point = self.commit(&tree, &[&last], what)?;
        self.points.push(point.clone());
        if self.config.mode == GitRollbackMode::Tag {
            self.tagged += 1;
            self.point_at(&self.tag(self.tagged), Some(&point))?;
        }
        let most = self.config.max_auto_commits;
        if most > 0 && self.points.len() > most {
            self.forget_the_oldest()?;
        }
        self.publish()?;
        Ok(true)
    }

    /// How many checkpoints there are to go back to, without the start.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether only the start is there to go back to.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Leaves the folder as it was in the checkpoint `n`; with 0, as it was at the
    /// start. Those after it are forgotten.
    pub fn go_back(&mut self, n: usize) -> Result<(), String> {
        let target = match n.checked_sub(1) {
            None => self.start.clone(),
            Some(i) => self
                .points
                .get(i)
                .cloned()
                .ok_or_else(|| format!("there are {} checkpoints, not {n}", self.len()))?,
        };
        self.restore(&target)?;
        if self.config.mode == GitRollbackMode::Tag {
            let first = self.tagged - self.points.len();
            for number in first + n + 1..=self.tagged {
                self.point_at(&self.tag(number), None)?;
            }
            self.tagged = first + n;
        }
        self.points.truncate(n);
        self.publish()
    }

    /// The task has ended: what is left where, to say it.
    ///
    /// If it went well, with a branch or with commits its work ends in the branch you
    /// were in: in one commit with `auto_squash_on_success`. With tags or a stash the
    /// changes stay in the folder, without a commit. `auto_cleanup_branch` deletes the
    /// branch, the tags or the stash, which are no longer needed.
    ///
    /// If it did not, the folder goes back to the start, and the last state of the agent
    /// stays in a branch, in its tags or in the stash.
    pub fn finish(mut self, success: bool) -> Result<String, String> {
        self.checkpoint("the end")?;
        if success {
            self.keep()
        } else {
            self.undo()
        }
    }

    fn keep(&mut self) -> Result<String, String> {
        let clean = self.config.auto_cleanup_branch;
        match self.config.mode {
            GitRollbackMode::Stash => {
                if clean {
                    self.drop_stash(&self.start)?;
                }
                return Ok("the changes are in the folder, without a commit".to_string());
            }
            GitRollbackMode::Tag => {
                if clean {
                    for number in self.tagged - self.points.len() + 1..=self.tagged {
                        self.point_at(&self.tag(number), None)?;
                    }
                }
                return Ok("the changes are in the folder, without a commit".to_string());
            }
            _ => {}
        }
        let Some(last) = self.points.last().cloned() else {
            return Ok("nothing has changed".to_string());
        };
        let mut done = last.clone();
        if self.config.auto_squash_on_success {
            let (tree, task) = (self.tree_of(&last)?, self.task.clone());
            done = self.commit(&tree, &[&self.head], &task)?;
        }
        let in_commits = self.config.mode == GitRollbackMode::Commit;
        let now = if in_commits { &last } else { &self.head };
        self.expect_head(now)
            .map_err(|e| format!("{e}. The work of the agent is in {last}"))?;
        self.move_head(&done, now)?;
        if clean && !in_commits {
            self.point_at(&self.branch(), None)?;
        }
        Ok(format!("the changes are in the commit {done}"))
    }

    fn undo(&mut self) -> Result<String, String> {
        if self.config.mode == GitRollbackMode::Stash {
            let tree = self.tree()?;
            let start = self.start.clone();
            if tree == self.tree_of(&start)? {
                self.drop_stash(&start)?;
                return Ok("nothing has changed".to_string());
            }
            self.stash(&tree, "what the agent left")?;
            self.restore(&start)?;
            self.drop_stash(&start)?;
            return Ok("the folder is as it was; what the agent did, in the stash".to_string());
        }
        let Some(last) = self.points.last().cloned() else {
            return Ok("nothing has changed".to_string());
        };
        let place = match self.config.mode {
            GitRollbackMode::Tag => self.tag(self.tagged),
            _ => self.branch(),
        };
        self.point_at(&place, Some(&last))?;
        self.restore(&self.start)?;
        if self.config.mode == GitRollbackMode::Commit {
            self.move_head(&self.head, &last)?;
        }
        let place = place.trim_start_matches("refs/heads/");
        Ok(format!(
            "the folder is as it was; what the agent did, in {place}"
        ))
    }

    // ---- the ways of git ----

    fn git(&self, args: &[&str]) -> Result<String, String> {
        run(&self.root, args, None)
    }

    /// The folder as a tree of git, with an index of its own: the one of the
    /// repository, with what is prepared in it, is not touched.
    fn tree(&self) -> Result<String, String> {
        let index = self.index()?;
        run(&self.root, &["add", "--all"], Some(&index.0))?;
        run(&self.root, &["write-tree"], Some(&index.0))
    }

    /// Leaves the folder as it is in `commit`. Only what differs is written.
    fn restore(&self, commit: &str) -> Result<(), String> {
        let index = self.index()?;
        run(&self.root, &["add", "--all"], Some(&index.0))?;
        let now = run(&self.root, &["write-tree"], Some(&index.0))?;
        let target = self.tree_of(commit)?;
        let change = ["read-tree", "-m", "-u", &now, &target];
        run(&self.root, &change, Some(&index.0)).map(|_| ())
    }

    /// An index that begins as the one of the repository, which spares reading again
    /// every file that has not changed.
    ///
    /// It keeps its date. Git reads again a file that is as new as the index, because it
    /// may have changed just after; with the date of the copy it would take it for known,
    /// and a change of the same size in the same second would be lost.
    fn index(&self) -> Result<OwnIndex, String> {
        let at = |name: &str| -> Result<PathBuf, String> {
            let path = self.git(&["rev-parse", "--git-path", name])?;
            Ok(self.root.join(path))
        };
        let tag = crate::unique_name::tag_at(crate::unique_name::now_nanos());
        let own = OwnIndex(at(&format!("ai-checkpoint-{tag}"))?);
        let index = at("index")?;
        let copied = std::fs::metadata(&index)
            .and_then(|known| known.modified())
            .and_then(|date| {
                std::fs::write(&own.0, std::fs::read(&index)?)?;
                let copy = std::fs::File::options().write(true).open(&own.0)?;
                copy.set_modified(date)
            });
        match copied {
            Ok(()) => Ok(own),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(own),
            Err(e) => Err(format!("the index of the repository cannot be copied: {e}")),
        }
    }

    fn tree_of(&self, commit: &str) -> Result<String, String> {
        self.git(&["rev-parse", "--verify", &format!("{commit}^{{tree}}")])
    }

    /// A commit that is in no branch yet. It runs no hook.
    fn commit(&self, tree: &str, parents: &[&str], what: &str) -> Result<String, String> {
        let message = format!("{} {}", self.config.commit_prefix, first_line(what));
        let mut args = Vec::new();
        // Without a name, git makes no commit
        if self.git(&["var", "GIT_COMMITTER_IDENT"]).is_err() {
            args.extend([
                "-c",
                "user.name=ai_assistant",
                "-c",
                "user.email=ai_assistant@localhost",
            ]);
        }
        args.extend(["commit-tree", tree, "-m", message.trim()]);
        for parent in parents {
            args.extend(["-p", parent]);
        }
        self.git(&args)
    }

    fn branch(&self) -> String {
        format!("refs/heads/{}", self.name)
    }

    fn tag(&self, number: usize) -> String {
        format!("refs/tags/{}-{number}", self.name)
    }

    fn point_at(&self, name: &str, commit: Option<&str>) -> Result<(), String> {
        match commit {
            Some(commit) => self.git(&["update-ref", name, commit]),
            None => self.git(&["update-ref", "-d", name]),
        }
        .map(|_| ())
    }

    /// Somebody else may have made a commit: then it is not for us to move.
    fn expect_head(&self, commit: &str) -> Result<(), String> {
        let now = self.git(&["rev-parse", "--verify", "HEAD^{commit}"])?;
        if now == commit {
            return Ok(());
        }
        Err(format!("HEAD is in {now}, and it was left in {commit}"))
    }

    /// Moves the branch of the user from `from` to `to`. The folder is already like that.
    fn move_head(&self, to: &str, from: &str) -> Result<(), String> {
        self.git(&["update-ref", "-m", "ai_assistant: agent", "HEAD", to, from])?;
        self.git(&["read-tree", to])?;
        // It only notes the dates of the files again, to compare sooner
        let _ = self.git(&["update-index", "-q", "--refresh"]);
        Ok(())
    }

    /// What the last checkpoint is, said where the mode says it.
    fn publish(&self) -> Result<(), String> {
        let last = self.points.last().map(String::as_str);
        match self.config.mode {
            GitRollbackMode::Branch => match last {
                Some(last) => self.point_at(&self.branch(), Some(last)),
                // There may be none yet
                None => self
                    .git(&["for-each-ref", &self.branch()])
                    .and_then(|there| {
                        if there.is_empty() {
                            return Ok(());
                        }
                        self.point_at(&self.branch(), None)
                    }),
            },
            GitRollbackMode::Commit => {
                let to = last.unwrap_or(&self.head).to_string();
                let now = self.git(&["rev-parse", "--verify", "HEAD^{commit}"])?;
                self.move_head(&to, &now)
            }
            _ => Ok(()),
        }
    }

    /// There are more than `max_auto_commits`. Of tags the first one goes; commits are
    /// joined in one, and then there is no going back to the ones in the middle.
    fn forget_the_oldest(&mut self) -> Result<(), String> {
        if self.config.mode == GitRollbackMode::Tag {
            let oldest = self.tagged + 1 - self.points.len();
            self.points.remove(0);
            return self.point_at(&self.tag(oldest), None);
        }
        let Some(last) = self.points.last().cloned() else {
            return Ok(());
        };
        let what = format!("{} (so far)", self.task);
        let one = self.commit(&self.tree_of(&last)?, &[&self.start], &what)?;
        self.points = vec![one];
        Ok(())
    }

    /// Puts a state in the stash, in the shape that `git stash` gives to its own.
    fn stash(&self, tree: &str, what: &str) -> Result<String, String> {
        let index = self.git(&["write-tree"])?;
        let index = self.commit(&index, &[&self.head], "index")?;
        let message = format!("{what}: {}", self.task);
        let state = self.commit(tree, &[&self.head, &index], &message)?;
        let message = format!("{} {message}", self.config.commit_prefix);
        self.git(&["stash", "store", "-m", message.trim(), &state])?;
        Ok(state)
    }

    fn drop_stash(&self, state: &str) -> Result<(), String> {
        let all = self.git(&["stash", "list", "--format=%H"])?;
        match all.lines().position(|line| line == state) {
            Some(n) => self
                .git(&["stash", "drop", "-q", &format!("stash@{{{n}}}")])
                .map(|_| ()),
            // Somebody has taken it out already
            None => Ok(()),
        }
    }
}

/// The file of an index, which goes when it is no longer used.
struct OwnIndex(PathBuf);

impl Drop for OwnIndex {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn first_line(text: &str) -> String {
    let line = text.trim().lines().next().unwrap_or_default();
    line.chars().take(72).collect()
}

fn run(dir: &Path, args: &[&str], index: Option<&Path>) -> Result<String, String> {
    let mut command = crate::os_tools::git_command();
    command.current_dir(dir).args(args);
    if let Some(index) = index {
        command.env("GIT_INDEX_FILE", index);
    }
    let output = command
        .output()
        .map_err(|e| format!("git cannot be run: {e}"))?;
    if !output.status.success() {
        let why = String::from_utf8_lossy(&output.stderr);
        let what = args.first().copied().unwrap_or_default();
        return Err(format!("git {what}: {}", why.trim()));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A repository with `a.txt` in its only commit, and an ignored file.
    fn repository() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        for args in [
            &["init", "-q"][..],
            &["config", "user.name", "Somebody"],
            &["config", "user.email", "somebody@example.com"],
            &["config", "core.autocrlf", "false"],
        ] {
            git(dir.path(), args);
        }
        write(&dir, "a.txt", "one\n");
        write(&dir, ".gitignore", "ignored\n");
        write(&dir, "ignored", "mine\n");
        git(dir.path(), &["add", "a.txt", ".gitignore"]);
        git(dir.path(), &["commit", "-q", "-m", "first"]);
        dir
    }

    fn git(dir: &Path, args: &[&str]) -> String {
        run(dir, args, None).unwrap()
    }

    fn write(dir: &tempfile::TempDir, name: &str, text: &str) {
        std::fs::write(dir.path().join(name), text).unwrap();
    }

    fn read(dir: &tempfile::TempDir, name: &str) -> Option<String> {
        std::fs::read_to_string(dir.path().join(name)).ok()
    }

    fn with(mode: GitRollbackMode) -> GitRollbackConfig {
        GitRollbackConfig {
            mode,
            ..GitRollbackConfig::default()
        }
    }

    /// Two iterations: it changes a file, and then it makes one and deletes the other.
    fn work(dir: &tempfile::TempDir, points: &mut GitCheckpoints) {
        write(dir, "a.txt", "two\n");
        points.checkpoint("iteration 1").unwrap();
        write(dir, "b.txt", "new\n");
        std::fs::remove_file(dir.path().join("a.txt")).unwrap();
        points.checkpoint("iteration 2").unwrap();
    }

    fn subjects(dir: &tempfile::TempDir) -> Vec<String> {
        let all = git(dir.path(), &["log", "--format=%s"]);
        all.lines().map(str::to_string).collect()
    }

    const ALL: [GitRollbackMode; 4] = [
        GitRollbackMode::Commit,
        GitRollbackMode::Branch,
        GitRollbackMode::Tag,
        GitRollbackMode::Stash,
    ];

    #[test]
    fn when_it_goes_wrong_everything_is_as_it_was_and_the_work_is_kept() {
        for mode in ALL {
            let dir = repository();
            let before = git(dir.path(), &["rev-parse", "HEAD"]);
            let mut points = GitCheckpoints::start(dir.path(), with(mode), "a task").unwrap();
            work(&dir, &mut points);
            let said = points.finish(false).unwrap();

            assert_eq!(read(&dir, "a.txt").as_deref(), Some("one\n"), "{mode:?}");
            assert_eq!(read(&dir, "b.txt"), None, "{mode:?}");
            assert_eq!(read(&dir, "ignored").as_deref(), Some("mine\n"), "{mode:?}");
            assert_eq!(git(dir.path(), &["rev-parse", "HEAD"]), before, "{mode:?}");
            assert_eq!(git(dir.path(), &["status", "--porcelain"]), "", "{mode:?}");
            let kept = if mode == GitRollbackMode::Stash {
                "stash@{0}"
            } else {
                said.rsplit(' ').next().unwrap()
            };
            let new = git(dir.path(), &["show", &format!("{kept}:b.txt")]);
            assert_eq!(new, "new", "{mode:?}: {said}");
        }
    }

    #[test]
    fn when_it_goes_well_its_work_is_where_the_mode_says() {
        for mode in ALL {
            for squash in [true, false] {
                let dir = repository();
                let mut config = with(mode);
                config.auto_squash_on_success = squash;
                let mut points = GitCheckpoints::start(dir.path(), config, "a task").unwrap();
                work(&dir, &mut points);
                points.finish(true).unwrap();

                let case = format!("{mode:?} {squash}");
                assert_eq!(read(&dir, "b.txt").as_deref(), Some("new\n"), "{case}");
                assert_eq!(read(&dir, "a.txt"), None, "{case}");
                let pending = git(dir.path(), &["status", "--porcelain"]);
                let in_commits = matches!(mode, GitRollbackMode::Commit | GitRollbackMode::Branch);
                assert_eq!(pending.is_empty(), in_commits, "{case}: {pending}");
                let expected: &[&str] = match (in_commits, squash) {
                    (false, _) => &["first"],
                    (true, true) => &["[ai-checkpoint] a task", "first"],
                    (true, false) => &[
                        "[ai-checkpoint] iteration 2",
                        "[ai-checkpoint] iteration 1",
                        "first",
                    ],
                };
                assert_eq!(subjects(&dir), expected, "{case}");
                // Nothing else is left behind
                let refs = git(dir.path(), &["for-each-ref", "--format=%(refname)"]);
                assert_eq!(refs.lines().count(), 1, "{case}: {refs}");
            }
        }
    }

    #[test]
    fn what_it_used_stays_if_it_is_not_to_be_cleaned() {
        for (mode, names) in [
            (GitRollbackMode::Branch, 1),
            (GitRollbackMode::Tag, 2),
            (GitRollbackMode::Stash, 1),
        ] {
            let dir = repository();
            let mut config = with(mode);
            config.auto_cleanup_branch = false;
            config.branch_prefix = "robot/".to_string();
            let mut points = GitCheckpoints::start(dir.path(), config, "a task").unwrap();
            work(&dir, &mut points);
            points.finish(true).unwrap();
            let refs = git(dir.path(), &["for-each-ref", "--format=%(refname)"]);
            let left = refs
                .lines()
                .filter(|name| name.contains("/robot/") || name.contains("stash"));
            assert_eq!(left.count(), names, "{mode:?}: {refs}");
        }
    }

    #[test]
    fn it_goes_back_to_any_of_them() {
        for mode in [
            GitRollbackMode::Commit,
            GitRollbackMode::Branch,
            GitRollbackMode::Tag,
        ] {
            let dir = repository();
            let mut points = GitCheckpoints::start(dir.path(), with(mode), "a task").unwrap();
            work(&dir, &mut points);
            assert!(!points.checkpoint("nothing").unwrap());
            assert_eq!(points.len(), 2);
            assert!(points.go_back(3).is_err());

            points.go_back(1).unwrap();
            assert_eq!(read(&dir, "a.txt").as_deref(), Some("two\n"), "{mode:?}");
            assert_eq!(read(&dir, "b.txt"), None, "{mode:?}");
            points.go_back(0).unwrap();
            assert_eq!(read(&dir, "a.txt").as_deref(), Some("one\n"), "{mode:?}");
            assert!(points.is_empty());
            assert_eq!(subjects(&dir), ["first"], "{mode:?}");
            let said = points.finish(true).unwrap();
            let nothing = mode == GitRollbackMode::Tag || said == "nothing has changed";
            assert!(nothing, "{mode:?}: {said}");
        }
    }

    /// The file changes with the same size and the same date that git knows.
    #[test]
    fn a_change_in_the_same_second_is_seen_and_undone() {
        let dir = repository();
        git(dir.path(), &["config", "core.trustctime", "false"]);
        let then = std::time::SystemTime::now() - std::time::Duration::from_secs(60);
        let date = |name: &str| {
            let file = std::fs::File::options()
                .write(true)
                .open(dir.path().join(name))
                .unwrap();
            file.set_modified(then).unwrap();
        };
        date("a.txt");
        git(dir.path(), &["add", "a.txt"]);
        let config = with(GitRollbackMode::Branch);
        let mut points = GitCheckpoints::start(dir.path(), config, "a task").unwrap();
        date(".git/index");
        write(&dir, "a.txt", "two\n");
        date("a.txt");
        assert!(points.checkpoint("the same size").unwrap());
        points.go_back(0).unwrap();
        assert_eq!(read(&dir, "a.txt").as_deref(), Some("one\n"));
    }

    #[test]
    fn there_are_never_more_than_it_says() {
        for (mode, left) in [
            (GitRollbackMode::Commit, 1),
            (GitRollbackMode::Branch, 1),
            (GitRollbackMode::Tag, 2),
        ] {
            let dir = repository();
            let mut config = with(mode);
            config.max_auto_commits = 2;
            let mut points = GitCheckpoints::start(dir.path(), config, "a task").unwrap();
            for text in ["1", "2", "3"] {
                write(&dir, "a.txt", text);
                points.checkpoint(text).unwrap();
            }
            assert_eq!(points.len(), left, "{mode:?}");
            let tags = git(dir.path(), &["tag"]).lines().count();
            assert_eq!(tags, if mode == GitRollbackMode::Tag { 2 } else { 0 });
            points.go_back(0).unwrap();
            assert_eq!(read(&dir, "a.txt").as_deref(), Some("one\n"), "{mode:?}");
            assert_eq!(git(dir.path(), &["tag"]), "");
        }
    }

    #[test]
    fn the_changes_of_the_user_do_not_end_in_the_commits_of_the_agent() {
        for mode in ALL {
            let dir = repository();
            write(&dir, "mine.txt", "half done\n");
            write(&dir, "a.txt", "half done\n");
            git(dir.path(), &["add", "a.txt"]);
            let before = git(dir.path(), &["status", "--porcelain"]);
            let started = GitCheckpoints::start(dir.path(), with(mode), "a task");
            if mode != GitRollbackMode::Stash {
                let error = started.err().unwrap();
                assert!(error.contains("Stash"), "{mode:?}: {error}");
                continue;
            }
            let mut points = started.unwrap();
            work(&dir, &mut points);
            write(&dir, "mine.txt", "broken\n");
            points.finish(false).unwrap();
            assert_eq!(read(&dir, "mine.txt").as_deref(), Some("half done\n"));
            assert_eq!(read(&dir, "a.txt").as_deref(), Some("half done\n"));
            // What was prepared for a commit still is
            assert_eq!(git(dir.path(), &["status", "--porcelain"]), before);
            assert_eq!(git(dir.path(), &["stash", "list"]).lines().count(), 1);
        }
    }

    #[test]
    fn a_commit_that_somebody_else_made_is_not_moved() {
        for mode in [GitRollbackMode::Commit, GitRollbackMode::Branch] {
            let dir = repository();
            let mut points = GitCheckpoints::start(dir.path(), with(mode), "a task").unwrap();
            work(&dir, &mut points);
            git(
                dir.path(),
                &["commit", "-q", "--allow-empty", "-m", "another"],
            );
            let error = points.finish(true).unwrap_err();
            assert!(error.contains("HEAD is in"), "{mode:?}: {error}");
            assert_eq!(subjects(&dir)[0], "another", "{mode:?}");
        }
    }

    #[test]
    fn what_cannot_be_done_is_said_at_the_start() {
        let dir = repository();
        let worktree = GitCheckpoints::start(dir.path(), with(GitRollbackMode::Worktree), "t");
        assert!(worktree.err().unwrap().contains("Worktree"));
        let mut config = with(GitRollbackMode::Branch);
        config.branch_prefix = "not a name ".to_string();
        let name = GitCheckpoints::start(dir.path(), config, "t").err();
        assert!(name.unwrap().contains("branch_prefix"));
        let empty = tempfile::tempdir().unwrap();
        run(empty.path(), &["init", "-q"], None).unwrap();
        let empty = GitCheckpoints::start(empty.path(), with(GitRollbackMode::Branch), "t");
        assert!(empty.err().unwrap().contains("no commit"));
    }
}
