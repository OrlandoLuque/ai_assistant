//! A configuration file, in an assistant.

use super::*;
use crate::config_file::ConfigFile;

impl AiAssistant {
    /// An assistant as the file in `path` says. See
    /// [`use_config_file`](Self::use_config_file).
    pub fn from_config_file(path: &Path) -> AiResult<Self> {
        let file = ConfigFile::load(path)?;
        let mut assistant = Self::new();
        assistant.use_config_file(&file, path.parent())?;
        Ok(assistant)
    }

    /// Do what `file` says: the provider and how it generates, and the sections
    /// `rag`, `security`, `anti_hallucination` and `quality_gates`. A
    /// `rag.database_path` that is not absolute is from `folder`.
    ///
    /// It is an error, and nothing changes, if something in it is not valid or needs a
    /// feature that this program was built without. The sections that are for the
    /// program, which [`sections_nobody_applies`](ConfigFile::sections_nobody_applies)
    /// names, are left with a warning in the log.
    pub fn use_config_file(&mut self, file: &ConfigFile, folder: Option<&Path>) -> AiResult<()> {
        file.validate()?;
        if let Some((section, feature)) = file.section_without_its_feature() {
            return Err(crate::error::ConfigError::InvalidValue {
                field: section.to_string(),
                value: "set".to_string(),
                expected: format!("a program built with the feature `{feature}`"),
            }
            .into());
        }
        let idle = file.sections_nobody_applies();
        if !idle.is_empty() {
            log::warn!("nothing applies these sections: {}", idle.join(", "));
        }
        self.load_config(file.to_ai_config());

        #[cfg(feature = "rag")]
        {
            let asked = &file.rag;
            let rag = self.rag_config_mut();
            rag.knowledge_rag_enabled = asked.knowledge_enabled;
            rag.conversation_rag_enabled = asked.conversation_enabled;
            rag.max_knowledge_tokens = asked.knowledge_tokens;
            rag.max_conversation_tokens = asked.conversation_tokens;
            rag.top_k_chunks = asked.top_k;
            rag.min_relevance_score = asked.min_relevance;
            rag.append_only_mode = asked.append_only;
            if let Some(path) = &asked.database_path {
                self.set_rag_path(&folder.unwrap_or(Path::new("")).join(path));
            }
        }
        #[cfg(not(feature = "rag"))]
        let _ = folder;

        #[cfg(feature = "security")]
        {
            use crate::security::*;
            let asked = &file.security;
            self.set_rate_limiter(asked.rate_limit_enabled.then(|| {
                RateLimiter::new(
                    RateLimitConfig::default()
                        .with_requests_per_minute(asked.requests_per_minute as usize)
                        .with_tokens_per_minute(usize::MAX)
                        .with_max_concurrent(usize::MAX)
                        .with_cooldown_seconds(0),
                )
            }));
            let clean = || InputSanitizer::new(SanitizationConfig::default());
            self.set_sanitizer(asked.sanitize_input.then(clean));
            let audit = || AuditLogger::new(AuditConfig::default());
            self.set_audit(asked.audit_logging.then(audit));
        }

        #[cfg(feature = "eval")]
        {
            self.anti_hallucination_config = file.anti_hallucination.to_config();
            let gates = file.gates();
            self.quality_gate_runner =
                (!gates.is_empty()).then(|| crate::quality_gates::QualityGateRunner::new(gates));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "rag", feature = "security", feature = "eval"))]
    #[test]
    fn what_the_file_says_is_what_the_assistant_does() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ai.toml");
        std::fs::write(
            &path,
            "[provider]\ntype = \"ollama\"\nmodel = \"m\"\n\
             [rag]\nknowledge_enabled = true\ntop_k = 7\nappend_only = true\ndatabase_path = \"k.db\"\n\
             [security]\nrate_limit_enabled = true\nrequests_per_minute = 1\naudit_logging = true\n\
             [anti_hallucination]\nenabled = true\nstrategy = \"verify-omit\"\nmax_verification_calls = 2\n\
             chain_of_verification = true\n\
             [[quality_gates]]\nname = \"g\"\nmetric = \"confidence\"\nthreshold = 0.5\n",
        )
        .unwrap();
        let mut ai = AiAssistant::from_config_file(&path).unwrap();
        assert_eq!(ai.config.selected_model, "m");
        let rag = ai.rag_config();
        assert!(rag.knowledge_rag_enabled && rag.append_only_mode && rag.top_k_chunks == 7);
        ai.register_knowledge_document("a", "# A\n\nSomething to keep.");
        ai.process_pending_documents();
        assert!(dir.path().join("k.db").exists());
        assert!(ai.delete_knowledge_document("a").is_err());

        assert!(ai.let_through("one").is_ok() && ai.let_through("two").is_err());
        assert_eq!(ai.audit().unwrap().get_events().len(), 2);
        assert_eq!(ai.take_in("a\u{7}b".to_string()), "ab");

        use crate::anti_hallucination::UngroundedClaimStrategy;
        let checking = ai.anti_hallucination_config.clone().unwrap();
        assert!(checking.enabled && checking.chain_of_verification);
        assert!(!checking.faithfulness_scoring && checking.max_extra_llm_calls == 2);
        assert_eq!(
            checking.ungrounded_strategy,
            UngroundedClaimStrategy::VerifyThenOmit
        );
        assert_eq!(ai.quality_gate_runner.as_ref().unwrap().gate_count(), 1);

        // And one that says none of it takes it away.
        ai.use_config_file(&ConfigFile::default(), None).unwrap();
        assert!(ai.audit().is_none() && ai.quality_gate_runner.is_none());
        assert!(ai.anti_hallucination_config.is_none());
        assert!(ai.let_through("one").is_ok() && ai.let_through("two").is_ok());
    }

    #[test]
    fn a_file_with_something_wrong_changes_nothing() {
        let mut file = ConfigFile::default();
        file.provider.model = "other".to_string();
        file.generation.temperature = 9.0;
        let mut ai = AiAssistant::new();
        assert!(ai.use_config_file(&file, None).is_err());
        assert_ne!(ai.config.selected_model, "other");
    }

    #[test]
    fn a_section_without_its_feature_is_refused() {
        let mut file = ConfigFile::default();
        file.rag.knowledge_enabled = true;
        let used = AiAssistant::new().use_config_file(&file, None);
        assert_eq!(used.is_ok(), cfg!(feature = "rag"));
    }
}
