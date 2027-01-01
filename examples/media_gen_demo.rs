//! Media generation demo.
//!
//! Run with: cargo run --example media_gen_demo --features media-generation
//!
//! Demonstrates image and video generation configuration,
//! provider setup, and router usage.
//! Note: actual generation requires API keys for external services.

use ai_assistant::{
    AspectRatio, ImageGenConfig, ImageProviderRouter, ImageQuality, OpenAiImageProvider,
    RunwayProvider, VideoGenConfig, VideoProviderRouter, VideoResolution,
};

// The generation configs are `#[non_exhaustive]`: build them from `default()` and
// override the fields of interest rather than with a struct literal.
#[allow(clippy::field_reassign_with_default)]
fn main() {
    println!("=== Media Generation Demo ===\n");

    // 1. Image generation config. `#[non_exhaustive]`, so chain from `default()`.
    let image_config = ImageGenConfig::default()
        .with_width(1024)
        .with_height(1024)
        .with_style(None)
        .with_quality(ImageQuality::HD)
        .with_num_images(1)
        .with_negative_prompt(Some("blurry, low quality".to_string()))
        .with_seed(Some(42))
        .with_guidance_scale(Some(7.5));

    println!("Image Generation Config:");
    println!("  Size: {}x{}", image_config.width, image_config.height);
    println!("  Quality: {:?}", image_config.quality);
    println!("  Seed: {:?}", image_config.seed);
    println!("  Guidance scale: {:?}", image_config.guidance_scale);

    // 2. OpenAI provider
    let openai = OpenAiImageProvider::new("sk-demo-key-not-real");
    println!("\nOpenAI Provider:");
    println!("  Model: {}", openai.model);
    println!("  Endpoint: {}", openai.endpoint);

    // 3. Image provider router
    let router = ImageProviderRouter::new();
    println!("\nImage Router: {:?}", router);

    // 4. Video generation config
    let video_config = VideoGenConfig::default()
        .with_duration_seconds(4.0)
        .with_fps(24)
        .with_resolution(VideoResolution::HD720)
        .with_aspect_ratio(AspectRatio::Widescreen)
        .with_style(Some("cinematic".to_string()))
        .with_seed(None)
        .with_image_prompt(None);

    println!("\nVideo Generation Config:");
    println!(
        "  Duration: {:?} s @ {:?} FPS",
        video_config.duration_seconds, video_config.fps
    );
    println!("  Resolution: {:?}", video_config.resolution);
    println!("  Aspect ratio: {:?}", video_config.aspect_ratio);
    println!("  Style: {:?}", video_config.style);

    // 5. Runway provider
    let runway = RunwayProvider::new("rk-demo-key-not-real");
    println!("\nRunway Provider:");
    println!("  Model: {}", runway.model);

    // 6. Video provider router
    let video_router = VideoProviderRouter::new();
    println!("\nVideo Router: {:?}", video_router);

    println!("\n=== Done (no API keys needed for demo) ===");
}
