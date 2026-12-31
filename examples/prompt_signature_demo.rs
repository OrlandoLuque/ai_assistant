//! DSPy-style prompt signature demo.
//!
//! Run with: cargo run --example prompt_signature_demo --features prompt-signatures
//!
//! Demonstrates prompt signatures, field types, compiled prompts,
//! and the bootstrap few-shot optimizer.

use ai_assistant::{
    BootstrapFewShot, CompiledPrompt, EvaluationBudget, ExactMatch, FieldType, PromptModel,
    Signature, SignatureField, TrainingExample,
};
use std::collections::HashMap;
use std::sync::Arc;

fn main() -> Result<(), ai_assistant::AiError> {
    println!("=== Prompt Signature Demo ===\n");

    // 1. Define a signature for sentiment classification
    let sig = Signature::new(
        "classify_sentiment",
        "Classify the sentiment of the given text.",
    )
    .with_instructions("Respond with exactly one of: positive, negative, neutral.")
    .add_input(SignatureField::new("text", "The text to analyze"))
    .add_output(
        SignatureField::new("sentiment", "The detected sentiment").with_type(FieldType::Text),
    )
    .add_output(
        SignatureField::new("confidence", "Confidence score 0-1").with_type(FieldType::Number),
    );

    println!("Signature: {}", sig.name);
    println!("Description: {}", sig.description);
    println!(
        "Inputs: {:?}",
        sig.inputs.iter().map(|f| &f.name).collect::<Vec<_>>()
    );
    println!(
        "Outputs: {:?}",
        sig.outputs.iter().map(|f| &f.name).collect::<Vec<_>>()
    );

    // 2. Compile the signature into a prompt template
    let compiled: CompiledPrompt = sig.compile();

    println!("\nSystem prompt (first 200 chars):");
    println!(
        "{}",
        &compiled.system_prompt[..compiled.system_prompt.len().min(200)]
    );

    println!("\nUser template:");
    println!("{}", compiled.user_template);

    // 3. Render with actual input values
    let mut inputs = std::collections::HashMap::new();
    inputs.insert(
        "text".to_string(),
        "I love this product! It works great.".to_string(),
    );

    let rendered = compiled.render(&inputs);
    println!("\nRendered prompt:");
    println!("{}", &rendered[..rendered.len().min(300)]);

    // 4. Look for the examples that help the model. This model is a rule, so
    // that the demo runs anywhere: put a call to yours in its place.
    let model: PromptModel = Arc::new(|prompt| {
        let asked = prompt.rsplit("text: ").next().unwrap_or("");
        let sentiment = if asked.contains("love") {
            "positive"
        } else {
            "negative"
        };
        Ok(format!("sentiment: {sentiment}\nconfidence: 0.9"))
    });
    let example = |text: &str, sentiment: &str| TrainingExample {
        inputs: HashMap::from([("text".to_string(), text.to_string())]),
        expected_outputs: HashMap::from([("sentiment".to_string(), sentiment.to_string())]),
    };
    let examples = [
        example("I love it", "positive"),
        example("It broke on the first day", "negative"),
        example("My sister would love this", "positive"),
        example("It arrived on Tuesday", "neutral"),
    ];
    let mut budget = EvaluationBudget::new(5, 10);
    let best = BootstrapFewShot::new(2, Box::new(ExactMatch))
        .with_model(model)
        .optimize(&sig, &examples, &mut budget)?;
    println!(
        "\nBootstrapFewShot: best score {:.2} after {} trials, showing {} examples",
        best.best_score,
        best.trials_run,
        best.best_prompt.examples.len()
    );

    println!("\n=== Done ===");
    Ok(())
}
