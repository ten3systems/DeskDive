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
    /// Where the person was looking, as fractions of the crop: a ring is drawn there.
    pub mark: Option<(f64, f64)>,
}

/// The crop around a gaze point when the window under it is wider or taller:
/// big enough for context, small enough to stay sharp at the planner's image size.
const GAZE_BOX: (i64, i64) = (1600, 1000);

impl View {
    /// The focused window's part of the screen, or None to send the whole screen
    /// (no focused window, unknown bounds, or a window that fills the screen).
    pub(crate) fn of(o: &crate::desktop::Observation) -> Option<Self> {
        if !crate::hands_free() {
            return None;
        }
        #[cfg(feature = "perception")]
        return Self::around(o, crate::perception::command_gaze());
        #[cfg(not(feature = "perception"))]
        Self::around(o, None)
    }

    /// With a gaze at command time: the window under the gaze (focused or not),
    /// narrowed to a box around the gaze if the window is bigger. Without one:
    /// the focused window.
    pub(crate) fn around(
        o: &crate::desktop::Observation,
        gaze: Option<crate::desktop::CommandGaze>,
    ) -> Option<Self> {
        let b = o.bounds;
        if b.width == 0 || b.height == 0 {
            return None;
        }
        let screen = [
            i64::from(b.x),
            i64::from(b.y),
            i64::from(b.x) + i64::from(b.width),
            i64::from(b.y) + i64::from(b.height),
        ];
        let gaze = gaze.filter(|g| {
            (screen[0] as f64..screen[2] as f64).contains(&g.x)
                && (screen[1] as f64..screen[3] as f64).contains(&g.y)
        });
        let [x0, y0, x1, y1] = match gaze {
            Some(g) => {
                let (gx, gy) = (g.x as i64, g.y as i64);
                let [wx0, wy0, wx1, wy1] = match g.window {
                    Some([x, y, w, h]) => [
                        x.max(screen[0]),
                        y.max(screen[1]),
                        (x + w).min(screen[2]),
                        (y + h).min(screen[3]),
                    ],
                    None => screen,
                };
                let fit = |lo: i64, hi: i64, at: i64, size: i64| {
                    if hi - lo <= size {
                        (lo, hi)
                    } else {
                        let start = (at - size / 2).clamp(lo, hi - size);
                        (start, start + size)
                    }
                };
                let (x0, x1) = fit(wx0, wx1, gx, GAZE_BOX.0);
                let (y0, y1) = fit(wy0, wy1, gy, GAZE_BOX.1);
                [x0, y0, x1, y1]
            }
            None => {
                let win = o.active_window.as_ref()?.bounds?;
                [
                    i64::from(win.x).max(screen[0]),
                    i64::from(win.y).max(screen[1]),
                    (i64::from(win.x) + i64::from(win.width)).min(screen[2]),
                    (i64::from(win.y) + i64::from(win.height)).min(screen[3]),
                ]
            }
        };
        let (w, h) = (x1 - x0, y1 - y0);
        if w < 200 || h < 150 {
            return None;
        }
        let view = Self {
            x: (x0 - screen[0]) as f64 / f64::from(b.width),
            y: (y0 - screen[1]) as f64 / f64::from(b.height),
            w: w as f64 / f64::from(b.width),
            h: h as f64 / f64::from(b.height),
            mark: gaze.map(|g| ((g.x - x0 as f64) / w as f64, (g.y - y0 as f64) / h as f64)),
        };
        (view.w * view.h < 0.9 || view.mark.is_some()).then_some(view)
    }

    pub(crate) fn crop(&self, frame: &RgbaImage) -> RgbaImage {
        let (fw, fh) = (f64::from(frame.width()), f64::from(frame.height()));
        let x = (self.x * fw).round() as u32;
        let y = (self.y * fh).round() as u32;
        let w = ((self.w * fw).round() as u32).clamp(1, frame.width() - x.min(frame.width() - 1));
        let h = ((self.h * fh).round() as u32).clamp(1, frame.height() - y.min(frame.height() - 1));
        let mut out = image::imageops::crop_imm(frame, x, y, w, h).to_image();
        if let Some((mx, my)) = self.mark {
            ring(&mut out, mx * f64::from(w), my * f64::from(h));
        }
        out
    }

    /// An image fraction to a screen fraction. Out-of-range input is left alone
    /// so validation still rejects it.
    pub(crate) fn to_screen(self, x: f64, y: f64) -> (f64, f64) {
        if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
            return (x, y);
        }
        (self.x + x * self.w, self.y + y * self.h)
    }
}

/// A red ring with a dark outline, visible on light and dark windows.
fn ring(img: &mut RgbaImage, cx: f64, cy: f64) {
    let (w, h) = img.dimensions();
    let r = (f64::from(w.max(h)) / 60.0).clamp(14.0, 36.0);
    let (x0, x1) = (
        ((cx - r - 4.0).max(0.0)) as u32,
        ((cx + r + 5.0) as u32).min(w),
    );
    let (y0, y1) = (
        ((cy - r - 4.0).max(0.0)) as u32,
        ((cy + r + 5.0) as u32).min(h),
    );
    for y in y0..y1 {
        for x in x0..x1 {
            let d = ((f64::from(x) - cx).powi(2) + (f64::from(y) - cy).powi(2)).sqrt();
            if (d - r).abs() <= 2.0 {
                img.put_pixel(x, y, image::Rgba([255, 32, 32, 255]));
            } else if (d - r).abs() <= 3.5 {
                img.put_pixel(x, y, image::Rgba([0, 0, 0, 255]));
            }
        }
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
            mark: None,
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

#[cfg(test)]
mod gaze_view_tests {
    use super::View;
    use crate::desktop::CommandGaze;
    use crate::desktop::{Observation, Rect, WindowInfo};

    fn obs() -> Observation {
        Observation {
            observation_id: 1,
            captured_at: tokio::time::Instant::now(),
            bounds: Rect {
                x: 0,
                y: 0,
                width: 5120,
                height: 1440,
            },
            frame: std::sync::Arc::new(image::RgbaImage::new(5120, 1440)),
            monitors: vec![],
            active_window: Some(WindowInfo {
                id: "1".into(),
                title: "focused".into(),
                app: None,
                editable: None,
                bounds: Some(Rect {
                    x: 0,
                    y: 0,
                    width: 1000,
                    height: 800,
                }),
            }),
            pointer: None,
        }
    }

    #[test]
    fn gaze_crops_the_window_looked_at_not_the_focused_one() {
        // Looking at an unfocused 2560x1440 window on the right, at (3840, 700).
        let g = CommandGaze {
            x: 3840.0,
            y: 700.0,
            window: Some([2560, 0, 2560, 1440]),
        };
        let v = View::around(&obs(), Some(g)).unwrap();
        // A 1600x1000 box centred on the gaze, inside that window.
        assert_eq!((v.x * 5120.0, v.w * 5120.0), (3040.0, 1600.0));
        assert_eq!((v.y * 1440.0, v.h * 1440.0), (200.0, 1000.0));
        assert_eq!(v.mark, Some((0.5, 0.5)));
        // A point at the ring maps back to the gaze on screen.
        let (x, y) = v.to_screen(0.5, 0.5);
        assert!((x * 5120.0 - 3840.0).abs() < 1e-6 && (y * 1440.0 - 700.0).abs() < 1e-6);
        let img = v.crop(&image::RgbaImage::new(5120, 1440));
        assert_eq!(img.dimensions(), (1600, 1000));
        // No gaze: the focused window.
        let f = View::around(&obs(), None).unwrap();
        assert_eq!((f.w * 5120.0, f.h * 1440.0, f.mark), (1000.0, 800.0, None));
    }
}
