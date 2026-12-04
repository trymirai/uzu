use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    #[default]
    System,
    Dark,
    Light,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RgbaColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl RgbaColor {
    pub const fn rgb(
        r: u8,
        g: u8,
        b: u8,
    ) -> Self {
        Self {
            r,
            g,
            b,
            a: 255,
        }
    }

    pub const fn rgba(
        r: u8,
        g: u8,
        b: u8,
        a: u8,
    ) -> Self {
        Self {
            r,
            g,
            b,
            a,
        }
    }

    pub const fn as_f32_rgba(self) -> [f32; 4] {
        [self.r as f32 / 255.0, self.g as f32 / 255.0, self.b as f32 / 255.0, self.a as f32 / 255.0]
    }
}

/// Canonical color and layout tokens extracted from `apps/mirai-gui/client/src/styles/theme.css`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThemePalette {
    pub is_dark: bool,
    pub background: RgbaColor,
    pub sidebar_background: RgbaColor,
    pub sidebar_item_selected: RgbaColor,
    pub sidebar_item_hover: RgbaColor,
    pub surface_secondary: RgbaColor,
    pub surface_tertiary: RgbaColor,
    pub surface_elevated: RgbaColor,
    pub surface_popover: RgbaColor,
    pub surface_soft: RgbaColor,
    pub user_bubble: RgbaColor,
    pub user_bubble_text: RgbaColor,
    pub primary: RgbaColor,
    pub primary_hover: RgbaColor,
    pub primary_contrast: RgbaColor,
    pub text_primary: RgbaColor,
    pub text_secondary: RgbaColor,
    pub text_muted: RgbaColor,
    pub text_disabled: RgbaColor,
    pub label_title: RgbaColor,
    pub label_muted: RgbaColor,
    pub border_default: RgbaColor,
    pub border_strong: RgbaColor,
    pub border_outlined: RgbaColor,
    pub control_fill: RgbaColor,
    pub control_fill_hover: RgbaColor,
    pub control_selected: RgbaColor,
    pub slider_track: RgbaColor,
    pub danger: RgbaColor,
    pub danger_bg: RgbaColor,
    pub success: RgbaColor,
    pub success_strong: RgbaColor,
    pub success_bg: RgbaColor,
    pub blue: RgbaColor,
    pub amber: RgbaColor,
    pub progress: RgbaColor,
    pub heart_pink: RgbaColor,
    pub focus_ring: RgbaColor,
    pub chart_series: [RgbaColor; 8],
}

impl ThemePalette {
    pub const fn light() -> Self {
        Self {
            is_dark: false,
            background: RgbaColor::rgb(0xfc, 0xfc, 0xfc),
            sidebar_background: RgbaColor::rgb(0xf5, 0xf5, 0xf5),
            sidebar_item_selected: RgbaColor::rgb(0xe1, 0xe1, 0xe1),
            sidebar_item_hover: RgbaColor::rgb(0xed, 0xed, 0xed),
            surface_secondary: RgbaColor::rgb(0xfc, 0xfc, 0xfc),
            surface_tertiary: RgbaColor::rgb(0xf0, 0xf0, 0xf0),
            surface_elevated: RgbaColor::rgb(0xff, 0xff, 0xff),
            surface_popover: RgbaColor::rgb(0xff, 0xff, 0xff),
            surface_soft: RgbaColor::rgb(0xf4, 0xf4, 0xf4),
            user_bubble: RgbaColor::rgb(0xe5, 0xe5, 0xe5),
            user_bubble_text: RgbaColor::rgb(0x00, 0x00, 0x00),
            primary: RgbaColor::rgb(0x20, 0x20, 0x20),
            primary_hover: RgbaColor::rgb(0x64, 0x64, 0x64),
            primary_contrast: RgbaColor::rgb(0xff, 0xff, 0xff),
            text_primary: RgbaColor::rgb(0x20, 0x20, 0x20),
            text_secondary: RgbaColor::rgb(0x64, 0x64, 0x64),
            text_muted: RgbaColor::rgb(0x83, 0x83, 0x83),
            text_disabled: RgbaColor::rgb(0xce, 0xce, 0xce),
            label_title: RgbaColor::rgb(0x00, 0x00, 0x00),
            label_muted: RgbaColor::rgb(0x52, 0x61, 0x68),
            border_default: RgbaColor::rgba(0x00, 0x00, 0x00, 26),
            border_strong: RgbaColor::rgba(0x00, 0x00, 0x00, 51),
            border_outlined: RgbaColor::rgba(0x00, 0x00, 0x00, 38),
            control_fill: RgbaColor::rgba(0x00, 0x00, 0x00, 15),
            control_fill_hover: RgbaColor::rgba(0x00, 0x00, 0x00, 23),
            control_selected: RgbaColor::rgb(0xff, 0xff, 0xff),
            slider_track: RgbaColor::rgb(0xe0, 0xe0, 0xe0),
            danger: RgbaColor::rgb(0xfb, 0x2c, 0x36),
            danger_bg: RgbaColor::rgba(0xfb, 0x2c, 0x36, 20),
            success: RgbaColor::rgb(0x00, 0xc7, 0x58),
            success_strong: RgbaColor::rgb(0x00, 0x87, 0x3c),
            success_bg: RgbaColor::rgba(0x00, 0xc7, 0x58, 20),
            blue: RgbaColor::rgb(0x30, 0x80, 0xff),
            amber: RgbaColor::rgb(0xf9, 0x9c, 0x00),
            progress: RgbaColor::rgb(0xff, 0x6a, 0x20),
            heart_pink: RgbaColor::rgb(0xff, 0x7a, 0x9c),
            focus_ring: RgbaColor::rgb(0x09, 0x69, 0xda),
            chart_series: [
                RgbaColor::rgb(0x30, 0x80, 0xff),
                RgbaColor::rgb(0x00, 0xc7, 0x58),
                RgbaColor::rgb(0xf9, 0x9c, 0x00),
                RgbaColor::rgb(0xff, 0x6a, 0x20),
                RgbaColor::rgb(0x8b, 0x5c, 0xf6),
                RgbaColor::rgb(0xec, 0x48, 0x99),
                RgbaColor::rgb(0x14, 0xb8, 0xa6),
                RgbaColor::rgb(0x64, 0x74, 0x8b),
            ],
        }
    }

    pub const fn dark() -> Self {
        Self {
            is_dark: true,
            background: RgbaColor::rgb(0x1c, 0x1c, 0x1c),
            sidebar_background: RgbaColor::rgb(0x16, 0x16, 0x16),
            sidebar_item_selected: RgbaColor::rgb(0x28, 0x28, 0x28),
            sidebar_item_hover: RgbaColor::rgb(0x20, 0x20, 0x20),
            surface_secondary: RgbaColor::rgb(0x2e, 0x2e, 0x2e),
            surface_tertiary: RgbaColor::rgb(0x3a, 0x3a, 0x3a),
            surface_elevated: RgbaColor::rgb(0x2e, 0x2e, 0x2e),
            surface_popover: RgbaColor::rgb(0x35, 0x35, 0x35),
            surface_soft: RgbaColor::rgb(0x2f, 0x2f, 0x2f),
            user_bubble: RgbaColor::rgb(0x2e, 0x2e, 0x2e),
            user_bubble_text: RgbaColor::rgb(0xee, 0xee, 0xee),
            primary: RgbaColor::rgb(0xee, 0xee, 0xee),
            primary_hover: RgbaColor::rgb(0xb5, 0xb5, 0xb5),
            primary_contrast: RgbaColor::rgb(0x26, 0x26, 0x26),
            text_primary: RgbaColor::rgb(0xee, 0xee, 0xee),
            text_secondary: RgbaColor::rgb(0xb5, 0xb5, 0xb5),
            text_muted: RgbaColor::rgb(0x8c, 0x8c, 0x8c),
            text_disabled: RgbaColor::rgb(0x55, 0x55, 0x55),
            label_title: RgbaColor::rgb(0xff, 0xff, 0xff),
            label_muted: RgbaColor::rgb(0x94, 0x94, 0x94),
            border_default: RgbaColor::rgba(0xff, 0xff, 0xff, 18),
            border_strong: RgbaColor::rgba(0xff, 0xff, 0xff, 51),
            border_outlined: RgbaColor::rgba(0xff, 0xff, 0xff, 31),
            control_fill: RgbaColor::rgba(0xff, 0xff, 0xff, 20),
            control_fill_hover: RgbaColor::rgba(0xff, 0xff, 0xff, 31),
            control_selected: RgbaColor::rgba(0xff, 0xff, 0xff, 36),
            slider_track: RgbaColor::rgb(0x50, 0x50, 0x50),
            danger: RgbaColor::rgb(0xfb, 0x2c, 0x36),
            danger_bg: RgbaColor::rgba(0xfb, 0x2c, 0x36, 20),
            success: RgbaColor::rgb(0x00, 0xc7, 0x58),
            success_strong: RgbaColor::rgb(0x3f, 0xd1, 0x7f),
            success_bg: RgbaColor::rgba(0x00, 0xc7, 0x58, 20),
            blue: RgbaColor::rgb(0x33, 0xbb, 0xff),
            amber: RgbaColor::rgb(0xf9, 0x9c, 0x00),
            progress: RgbaColor::rgb(0xff, 0x6a, 0x20),
            heart_pink: RgbaColor::rgb(0xff, 0x7a, 0x9c),
            focus_ring: RgbaColor::rgb(0x58, 0xa6, 0xff),
            chart_series: [
                RgbaColor::rgb(0x58, 0xa6, 0xff),
                RgbaColor::rgb(0x3f, 0xd1, 0x7f),
                RgbaColor::rgb(0xf9, 0x9c, 0x00),
                RgbaColor::rgb(0xff, 0x6a, 0x20),
                RgbaColor::rgb(0xa7, 0x8b, 0xfa),
                RgbaColor::rgb(0xf4, 0x72, 0xb6),
                RgbaColor::rgb(0x2d, 0xd4, 0xbf),
                RgbaColor::rgb(0x94, 0xa3, 0xb8),
            ],
        }
    }

    pub const fn resolve(
        mode: ThemeMode,
        system_dark: bool,
    ) -> Self {
        match mode {
            ThemeMode::Dark => Self::dark(),
            ThemeMode::Light => Self::light(),
            ThemeMode::System => {
                if system_dark {
                    Self::dark()
                } else {
                    Self::light()
                }
            },
        }
    }
}

pub const CHAT_WIDTH_NARROW: u32 = 768;
pub const CHAT_WIDTH_MEDIUM: u32 = 1000;
pub const CHAT_WIDTH_WIDE: u32 = 1200;
pub const MOBILE_BREAKPOINT_PX: u32 = 1050;
pub const SIDEBAR_DEFAULT_WIDTH_PX: u32 = 248;
pub const SIDEBAR_MIN_WIDTH_PX: u32 = 200;
pub const SIDEBAR_MAX_WIDTH_PX: u32 = 360;
pub const WINDOW_MIN_WIDTH_PX: u32 = 390;
pub const WINDOW_MIN_HEIGHT_PX: u32 = 400;
