use std::sync::Arc;

use base64::{Engine, engine::general_purpose::STANDARD};
use image::{DynamicImage, RgbaImage, codecs::jpeg::JpegEncoder, imageops::FilterType};
use serde_json::Value;

use crate::{control::ResultMsg, models::ModelError};

tokio::task_local! {
    /// The part of the observation the planner's screenshot showed, while its reply is parsed.
    pub(crate) static VIEW: Option<View>;
}

/// A crop of the observation, as fractions of its width and height. The planner
/// sees only the focused window (upstream #188: grounding 13/17 -> 17/17), and
/// its points are fractions of that image; `to_screen` is the one place they
/// become fractions of the screen, so everything downstream stays screen-relative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct View {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl View {
    /// The focused window's part of the screen, or None to send the whole screen
    /// (no focused window, unknown bounds, or a window that fills the screen).
    pub(crate) fn of(o: &crate::desktop::Observation) -> Option<Self> {
        let win = o.active_window.as_ref()?.bounds?;
        let b = o.bounds;
        let x0 = win.x.max(b.x);
        let y0 = win.y.max(b.y);
        let x1 = (i64::from(win.x) + i64::from(win.width)).min(i64::from(b.x) + i64::from(b.width));
        let y1 =
            (i64::from(win.y) + i64::from(win.height)).min(i64::from(b.y) + i64::from(b.height));
        let (w, h) = (x1 - i64::from(x0), y1 - i64::from(y0));
        if w < 200 || h < 150 || b.width == 0 || b.height == 0 {
            return None;
        }
        let view = Self {
            x: f64::from(x0 - b.x) / f64::from(b.width),
            y: f64::from(y0 - b.y) / f64::from(b.height),
            w: w as f64 / f64::from(b.width),
            h: h as f64 / f64::from(b.height),
        };
        (view.w * view.h < 0.9).then_some(view)
    }

    pub(crate) fn crop(&self, frame: &RgbaImage) -> RgbaImage {
        let (fw, fh) = (f64::from(frame.width()), f64::from(frame.height()));
        let x = (self.x * fw).round() as u32;
        let y = (self.y * fh).round() as u32;
        let w = ((self.w * fw).round() as u32).clamp(1, frame.width() - x.min(frame.width() - 1));
        let h = ((self.h * fh).round() as u32).clamp(1, frame.height() - y.min(frame.height() - 1));
        image::imageops::crop_imm(frame, x, y, w, h).to_image()
    }

    /// An image fraction to a screen fraction. Out-of-range input is left alone
    /// so validation still rejects it.
    pub(crate) fn to_screen(&self, x: f64, y: f64) -> (f64, f64) {
        if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
            return (x, y);
        }
        (self.x + x * self.w, self.y + y * self.h)
    }
}

#[derive(Clone, Debug)]
pub struct Vision {
    pub vision_max_edge: u32,
    pub image_detail: String,
}

impl Default for Vision {
    fn default() -> Self {
        Self {
            vision_max_edge: 1024,
            image_detail: "auto".into(),
        }
    }
}

impl From<&crate::config::ProviderConfig> for Vision {
    fn from(provider: &crate::config::ProviderConfig) -> Self {
        let defaults = Self::default();
        Self {
            vision_max_edge: provider.vision_max_edge.unwrap_or(defaults.vision_max_edge),
            image_detail: provider
                .vision_detail
                .clone()
                .unwrap_or(defaults.image_detail),
        }
    }
}

impl Vision {
    pub(in crate::models) fn validate(self) -> Result<Self, ModelError> {
        if self.vision_max_edge == 0
            || !matches!(
                self.image_detail.as_str(),
                "auto" | "high" | "low" | "original"
            )
        {
            return Err(ModelError::Config(
                "Invalid brain viewport size or image detail".into(),
            ));
        }
        Ok(self)
    }
}

/// Encode off the async executor, preserving aspect ratio without upscaling.
pub async fn jpeg(frame: Arc<RgbaImage>, limit: u32) -> Result<String, ModelError> {
    encode(frame, limit, usize::MAX).await
}

pub(in crate::models) async fn realtime_jpeg(
    frame: Arc<RgbaImage>,
    limit: u32,
) -> Result<String, ModelError> {
    encode(frame, limit, 256 * 1024).await
}

async fn encode(frame: Arc<RgbaImage>, limit: u32, max_bytes: usize) -> Result<String, ModelError> {
    tokio::task::spawn_blocking(move || {
        if frame.width() == 0 || frame.height() == 0 {
            return Err(ModelError::Protocol("Empty screen capture".into()));
        }
        let image = DynamicImage::ImageRgba8(Arc::unwrap_or_clone(frame));
        let image = if image.width().max(image.height()) > limit {
            image.resize(limit, limit, FilterType::Triangle)
        } else {
            image
        };
        let mut rgb = image.into_rgb8();
        loop {
            let mut bytes = Vec::new();
            JpegEncoder::new_with_quality(&mut bytes, 85)
                .encode_image(&rgb)
                .map_err(|_| ModelError::Protocol("Cannot encode screen capture".into()))?;
            if bytes.len().div_ceil(3) * 4 <= max_bytes {
                return Ok(STANDARD.encode(bytes));
            }
            rgb = image::imageops::resize(
                &rgb,
                (rgb.width() * 3 / 4).max(1),
                (rgb.height() * 3 / 4).max(1),
                FilterType::Triangle,
            );
        }
    })
    .await
    .map_err(|_| ModelError::Unavailable("Image encoder".into()))?
}

pub fn tool_result(result: ResultMsg) -> Value {
    result.wire_payload()
}

pub(in crate::models) fn pcm(encoded: &str) -> Result<crate::models::Pcm, ModelError> {
    use super::transport::invalid_response;
    let bytes = STANDARD.decode(encoded).map_err(|_| invalid_response())?;
    if !bytes.len().is_multiple_of(2) {
        return Err(invalid_response());
    }
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|s| i16::from_le_bytes(*s))
        .collect())
}

#[cfg(test)]
mod view_tests {
    use super::View;

    #[test]
    fn image_fractions_map_to_the_screen_through_the_crop() {
        // A window at (2560,360) sized 1280x720 on a 5120x1440 screen.
        let v = View {
            x: 0.5,
            y: 0.25,
            w: 0.25,
            h: 0.5,
        };
        assert_eq!(v.to_screen(0.0, 0.0), (0.5, 0.25));
        assert_eq!(v.to_screen(1.0, 1.0), (0.75, 0.75));
        assert_eq!(v.to_screen(0.5, 0.5), (0.625, 0.5));
        // Out of range stays as is, so validation still rejects it.
        assert_eq!(v.to_screen(69.0, 0.5), (69.0, 0.5));
        let frame = image::RgbaImage::new(5120, 1440);
        assert_eq!(v.crop(&frame).dimensions(), (1280, 720));
    }
}
