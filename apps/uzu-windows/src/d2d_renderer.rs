use std::{collections::HashMap, mem::ManuallyDrop};

use uzu_app_core::{
    BirdGamePhase, CatDrawOp, CatPaintTone, CatalogViewModel, ChartSpec, ChartType, ChatThreadViewModel,
    CleanupCategory, CleanupPreview, DownloadCommand, DownloadPhaseKind, FooterViewModel, IconId, InlineSpan,
    MarkdownBlock, MessageSender, ReasoningEffort, RgbaColor, SettingsViewModel, ThemeMode, ThemePalette,
    TranscriptItem, ZoomStep, build_render_frame, extract_family, format_bytes, icon_spec, normalize_chart_geometry,
    parse_markdown, split_model_name,
};
use windows::Win32::{
    Foundation::HWND,
    Graphics::{
        Direct2D::{
            Common::{D2D_RECT_F, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT},
            D2D1_ANTIALIAS_MODE_PER_PRIMITIVE, D2D1_BITMAP_OPTIONS_CANNOT_DRAW, D2D1_BITMAP_OPTIONS_TARGET,
            D2D1_BITMAP_PROPERTIES1, D2D1_CAP_STYLE_ROUND, D2D1_DEVICE_CONTEXT_OPTIONS_NONE,
            D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT, D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_LINE_JOIN_MITER,
            D2D1_LINE_JOIN_ROUND, D2D1_ROUNDED_RECT, D2D1_STROKE_STYLE_PROPERTIES, D2D1_STROKE_STYLE_PROPERTIES1,
            D2D1CreateFactory, ID2D1Device, ID2D1DeviceContext, ID2D1Factory1, ID2D1PathGeometry1,
            ID2D1SolidColorBrush, ID2D1StrokeStyle1,
        },
        Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_10_0, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1},
        Direct3D11::{D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice, ID3D11Device},
        DirectWrite::{
            DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD,
            DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_METRICS, DWriteCreateFactory,
            IDWriteFactory, IDWriteTextFormat,
        },
        Dxgi::{
            Common::{DXGI_ALPHA_MODE_IGNORE, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC},
            DXGI_PRESENT, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG,
            DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL, DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIDevice, IDXGIFactory2,
            IDXGISurface, IDXGISwapChain1,
        },
    },
};
use windows_core::{BOOL, Interface, h};
use windows_numerics::{Matrix3x2, Vector2};

use crate::{
    app::{AppController, FocusTarget, HitBox, RectF, Route, UiAction},
    error::WindowsAppResult,
    svg_path::{ParsedSvgPath, build_d2d_path, cat_cmds_to_svg_commands, parse_svg_path},
};

pub struct D2dRenderer {
    d3d_device: ID3D11Device,
    d2d_factory: ID2D1Factory1,
    d2d_device: ID2D1Device,
    d2d_ctx: ID2D1DeviceContext,
    swap_chain: IDXGISwapChain1,
    dwrite: IDWriteFactory,
    fmt_body: IDWriteTextFormat,
    fmt_body_bold: IDWriteTextFormat,
    fmt_small: IDWriteTextFormat,
    fmt_title: IDWriteTextFormat,
    fmt_hero: IDWriteTextFormat,
    fmt_mono: IDWriteTextFormat,
    stroke_round: ID2D1StrokeStyle1,
    stroke_flat: ID2D1StrokeStyle1,
    icon_paths: HashMap<(IconId, usize), (ParsedSvgPath, ID2D1PathGeometry1)>,
    dpi: f32,
    width_px: u32,
    height_px: u32,
}

impl D2dRenderer {
    pub fn new(
        hwnd: HWND,
        width_px: u32,
        height_px: u32,
        dpi: f32,
    ) -> WindowsAppResult<Self> {
        unsafe {
            let feature_levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0];
            let mut d3d_opt: Option<ID3D11Device> = None;
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                Default::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&feature_levels),
                D3D11_SDK_VERSION,
                Some(&mut d3d_opt),
                None,
                None,
            )?;
            let d3d_device = d3d_opt.expect("D3D11 device created");
            let dxgi_device: IDXGIDevice = d3d_device.cast()?;
            let dxgi_adapter = dxgi_device.GetAdapter()?;
            let dxgi_factory: IDXGIFactory2 = dxgi_adapter.GetParent()?;

            let swap_desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width_px.max(1),
                Height: height_px.max(1),
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                Stereo: BOOL(0),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                Scaling: DXGI_SCALING_STRETCH,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
                AlphaMode: DXGI_ALPHA_MODE_IGNORE,
                Flags: 0,
            };
            let swap_chain = dxgi_factory.CreateSwapChainForHwnd(&d3d_device, hwnd, &swap_desc, None, None)?;

            let d2d_factory: ID2D1Factory1 = D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)?;
            let d2d_device = d2d_factory.CreateDevice(&dxgi_device)?;
            let d2d_ctx = d2d_device.CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE)?;

            let dwrite: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)?;
            let locale = h!("en-us");
            let ui_family = h!("Segoe UI Variable");
            let mono_family = h!("Cascadia Mono");

            let fmt_body = dwrite.CreateTextFormat(
                ui_family,
                None,
                DWRITE_FONT_WEIGHT_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                14.5,
                locale,
            )?;
            let fmt_body_bold = dwrite.CreateTextFormat(
                ui_family,
                None,
                DWRITE_FONT_WEIGHT_SEMI_BOLD,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                14.5,
                locale,
            )?;
            let fmt_small = dwrite.CreateTextFormat(
                ui_family,
                None,
                DWRITE_FONT_WEIGHT_MEDIUM,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                12.0,
                locale,
            )?;
            let fmt_title = dwrite.CreateTextFormat(
                ui_family,
                None,
                DWRITE_FONT_WEIGHT_SEMI_BOLD,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                16.0,
                locale,
            )?;
            let fmt_hero = dwrite.CreateTextFormat(
                ui_family,
                None,
                DWRITE_FONT_WEIGHT_SEMI_BOLD,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                28.0,
                locale,
            )?;
            let fmt_mono = dwrite.CreateTextFormat(
                mono_family,
                None,
                DWRITE_FONT_WEIGHT_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                13.0,
                locale,
            )?;

            let round_props = D2D1_STROKE_STYLE_PROPERTIES1 {
                startCap: D2D1_CAP_STYLE_ROUND,
                endCap: D2D1_CAP_STYLE_ROUND,
                lineJoin: D2D1_LINE_JOIN_ROUND,
                ..Default::default()
            };
            let stroke_round = d2d_factory.CreateStrokeStyle(&round_props, None)?;
            let flat_props = D2D1_STROKE_STYLE_PROPERTIES1 {
                lineJoin: D2D1_LINE_JOIN_MITER,
                ..Default::default()
            };
            let stroke_flat = d2d_factory.CreateStrokeStyle(&flat_props, None)?;
            let _ = D2D1_STROKE_STYLE_PROPERTIES::default();

            let renderer = Self {
                d3d_device,
                d2d_factory,
                d2d_device,
                d2d_ctx,
                swap_chain,
                dwrite,
                fmt_body,
                fmt_body_bold,
                fmt_small,
                fmt_title,
                fmt_hero,
                fmt_mono,
                stroke_round,
                stroke_flat,
                icon_paths: HashMap::new(),
                dpi,
                width_px: width_px.max(1),
                height_px: height_px.max(1),
            };
            renderer.bind_target()?;
            Ok(renderer)
        }
    }

    pub fn resize(
        &mut self,
        width_px: u32,
        height_px: u32,
        dpi: f32,
    ) -> WindowsAppResult<()> {
        self.width_px = width_px.max(1);
        self.height_px = height_px.max(1);
        self.dpi = dpi;
        unsafe {
            self.d2d_ctx.SetTarget(None);
            self.swap_chain.ResizeBuffers(
                2,
                self.width_px,
                self.height_px,
                DXGI_FORMAT_B8G8R8A8_UNORM,
                DXGI_SWAP_CHAIN_FLAG(0),
            )?;
        }
        self.bind_target()?;
        Ok(())
    }

    fn bind_target(&self) -> WindowsAppResult<()> {
        unsafe {
            let surface: IDXGISurface = self.swap_chain.GetBuffer(0)?;
            let props = D2D1_BITMAP_PROPERTIES1 {
                pixelFormat: D2D1_PIXEL_FORMAT {
                    format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                },
                dpiX: self.dpi,
                dpiY: self.dpi,
                bitmapOptions: D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
                colorContext: ManuallyDrop::new(None),
            };
            let bitmap = self.d2d_ctx.CreateBitmapFromDxgiSurface(&surface, Some(&props))?;
            self.d2d_ctx.SetTarget(&bitmap);
            self.d2d_ctx.SetDpi(self.dpi, self.dpi);
        }
        Ok(())
    }

    pub fn render(
        &mut self,
        app: &mut AppController,
    ) -> WindowsAppResult<()> {
        app.hit_boxes.clear();
        app.caption_rects.clear();
        app.cat_rect = None;
        app.bird_arena_rect = None;
        app.thread_rect = None;
        app.sidebar_rect = None;
        app.main_rect = None;

        let scale = (self.dpi / 96.0).max(1.0);
        let win_w = (self.width_px as f32) / scale;
        let win_h = (self.height_px as f32) / scale;

        let snapshot = {
            let m = app.model.lock().expect("model lock poisoned");
            (
                m.is_ready,
                m.startup_error.clone(),
                m.route,
                m.sidebar_open,
                m.palette,
                m.settings.clone(),
                m.welcome_analytics,
                m.conversations.clone(),
                m.active_chat_id.clone(),
                m.active_thread.clone(),
                m.live_stream.clone(),
                m.catalog.clone(),
                m.footer.clone(),
                m.selected_model_repo_id.clone(),
                m.selected_effort,
                m.sampling_greedy,
                m.enable_tools,
                m.active_run_id.clone(),
                m.greeting.clone(),
                m.cleanup_preview.clone(),
                m.banner_message.clone(),
            )
        };

        let (
            is_ready,
            startup_error,
            route,
            sidebar_open,
            palette,
            settings,
            welcome_analytics,
            conversations,
            active_chat_id,
            active_thread,
            live_stream,
            catalog,
            footer,
            selected_model_repo_id,
            selected_effort,
            sampling_greedy,
            enable_tools,
            active_run_id,
            greeting,
            cleanup_preview,
            banner_message,
        ) = snapshot;

        let _ = (&self.d3d_device, &self.d2d_device);

        unsafe {
            self.d2d_ctx.BeginDraw();
            self.d2d_ctx.SetTransform(&Matrix3x2::identity());
            self.d2d_ctx.Clear(Some(&to_d2d_color(palette.background)));

            let title_h = 38.0_f32;
            let title_str = match route {
                Route::Welcome => "Uzu".to_string(),
                Route::Chat => active_thread.as_ref().map(|t| t.title.clone()).unwrap_or_else(|| "Uzu".to_string()),
                Route::Models => "Models".to_string(),
                Route::Settings => "Settings".to_string(),
            };
            self.draw_titlebar(app, win_w, title_h, &title_str, &palette);

            if let Some(err) = startup_error {
                self.draw_text(
                    &err,
                    &self.fmt_body,
                    RectF {
                        x: 40.0,
                        y: win_h / 2.0 - 20.0,
                        w: win_w - 80.0,
                        h: 40.0,
                    },
                    palette.danger,
                    true,
                );
            } else if !is_ready {
                let cx = win_w / 2.0 - 60.0;
                let cy = win_h / 2.0 - 60.0;
                self.draw_cat(
                    app,
                    RectF {
                        x: cx,
                        y: cy,
                        w: 120.0,
                        h: 120.0,
                    },
                    &palette,
                );
            } else if route == Route::Welcome {
                self.draw_welcome(
                    app,
                    RectF {
                        x: 0.0,
                        y: title_h,
                        w: win_w,
                        h: win_h - title_h,
                    },
                    welcome_analytics,
                    &palette,
                );
            } else {
                let show_sidebar = sidebar_open && win_w >= 620.0;
                let sidebar_w = if show_sidebar {
                    256.0
                } else {
                    0.0
                };
                if show_sidebar {
                    let s_rect = RectF {
                        x: 0.0,
                        y: title_h,
                        w: sidebar_w,
                        h: win_h - title_h,
                    };
                    app.sidebar_rect = Some(s_rect);
                    self.draw_sidebar(
                        app,
                        s_rect,
                        route,
                        &conversations,
                        active_chat_id.as_deref(),
                        footer.as_ref(),
                        &palette,
                    );
                }

                let m_rect = RectF {
                    x: sidebar_w,
                    y: title_h,
                    w: (win_w - sidebar_w).max(1.0),
                    h: (win_h - title_h).max(1.0),
                };
                app.main_rect = Some(m_rect);

                match route {
                    Route::Welcome => {},
                    Route::Chat => {
                        self.draw_chat_workspace(
                            app,
                            m_rect,
                            active_chat_id.as_deref(),
                            active_thread.as_ref(),
                            live_stream.as_ref(),
                            catalog.as_ref(),
                            selected_model_repo_id.as_deref(),
                            selected_effort,
                            sampling_greedy,
                            enable_tools,
                            active_run_id.is_some(),
                            greeting.as_ref().map(|g| (g.title, g.subtitle)),
                            &palette,
                        );
                    },
                    Route::Models => {
                        self.draw_models_view(
                            app,
                            m_rect,
                            catalog.as_ref(),
                            selected_model_repo_id.as_deref(),
                            &palette,
                        );
                    },
                    Route::Settings => {
                        self.draw_settings_view(app, m_rect, &settings, cleanup_preview.as_ref(), &palette);
                    },
                }

                if app.bird_game_active {
                    self.draw_bird_overlay(app, win_w, win_h, &palette);
                }
            }

            if let Some(msg) = banner_message {
                let banner = RectF {
                    x: win_w - 380.0,
                    y: title_h + 12.0,
                    w: 360.0,
                    h: 42.0,
                };
                self.fill_rounded(banner, 10.0, palette.danger_bg)?;
                self.stroke_rounded(banner, 10.0, palette.danger, 1.0)?;
                self.draw_text(
                    &msg,
                    &self.fmt_small,
                    RectF {
                        x: banner.x + 12.0,
                        y: banner.y + 8.0,
                        w: banner.w - 24.0,
                        h: 26.0,
                    },
                    palette.danger,
                    false,
                );
            }

            self.d2d_ctx.EndDraw(None, None)?;
            self.swap_chain.Present(1, DXGI_PRESENT(0)).ok()?;
        }
        Ok(())
    }

    fn draw_titlebar(
        &mut self,
        app: &mut AppController,
        win_w: f32,
        title_h: f32,
        title: &str,
        palette: &ThemePalette,
    ) {
        let _ = self.fill_rect(
            RectF {
                x: 0.0,
                y: 0.0,
                w: win_w,
                h: title_h,
            },
            palette.sidebar_background,
        );
        let sidebar_btn = RectF {
            x: 10.0,
            y: 5.0,
            w: 28.0,
            h: 28.0,
        };
        let new_chat_btn = RectF {
            x: 44.0,
            y: 5.0,
            w: 28.0,
            h: 28.0,
        };
        self.draw_icon_button(app, sidebar_btn, IconId::Sidebar, UiAction::ToggleSidebar, palette);
        self.draw_icon_button(app, new_chat_btn, IconId::NewChat, UiAction::NewChat, palette);

        let min_btn = RectF {
            x: win_w - 138.0,
            y: 0.0,
            w: 46.0,
            h: title_h,
        };
        let max_btn = RectF {
            x: win_w - 92.0,
            y: 0.0,
            w: 46.0,
            h: title_h,
        };
        let close_btn = RectF {
            x: win_w - 46.0,
            y: 0.0,
            w: 46.0,
            h: title_h,
        };
        app.maximize_button_rect = Some(max_btn);

        let _ = self.draw_icon(
            IconId::Minus,
            RectF {
                x: min_btn.x + 15.0,
                y: 11.0,
                w: 16.0,
                h: 16.0,
            },
            palette.text_secondary,
        );
        app.hit_boxes.push(HitBox {
            x: min_btn.x,
            y: min_btn.y,
            w: min_btn.w,
            h: min_btn.h,
            action: UiAction::MinimizeWindow,
        });

        let max_box = RectF {
            x: max_btn.x + 17.0,
            y: 13.0,
            w: 12.0,
            h: 12.0,
        };
        let _ = self.stroke_rounded(max_box, 2.0, palette.text_secondary, 1.3);
        app.hit_boxes.push(HitBox {
            x: max_btn.x,
            y: max_btn.y,
            w: max_btn.w,
            h: max_btn.h,
            action: UiAction::MaximizeWindow,
        });

        let _ = self.draw_icon(
            IconId::Close,
            RectF {
                x: close_btn.x + 15.0,
                y: 11.0,
                w: 16.0,
                h: 16.0,
            },
            palette.text_secondary,
        );
        app.hit_boxes.push(HitBox {
            x: close_btn.x,
            y: close_btn.y,
            w: close_btn.w,
            h: close_btn.h,
            action: UiAction::CloseWindow,
        });

        let drag_rect = RectF {
            x: 84.0,
            y: 0.0,
            w: (win_w - 224.0).max(20.0),
            h: title_h,
        };
        app.caption_rects.push(drag_rect);
        self.draw_text(
            title,
            &self.fmt_small,
            RectF {
                x: drag_rect.x,
                y: 10.0,
                w: drag_rect.w,
                h: 20.0,
            },
            palette.text_primary,
            true,
        );
    }

    fn draw_sidebar(
        &mut self,
        app: &mut AppController,
        rect: RectF,
        route: Route,
        conversations: &[uzu_app_core::ConversationSummary],
        active_chat_id: Option<&str>,
        footer: Option<&FooterViewModel>,
        palette: &ThemePalette,
    ) {
        let _ = self.fill_rect(rect, palette.sidebar_background);
        let _ = self.draw_line(
            [rect.x + rect.w - 0.5, rect.y],
            [rect.x + rect.w - 0.5, rect.y + rect.h],
            palette.border_default,
            1.0,
        );

        let pad = 12.0;
        let inner_w = rect.w - pad * 2.0;
        let tab_w = (inner_w - 12.0) / 3.0;
        let mut y = rect.y + 10.0;

        for (i, (label, target, icon)) in [
            ("Chats", Route::Chat, IconId::Chats),
            ("Models", Route::Models, IconId::Models),
            ("Settings", Route::Settings, IconId::Settings),
        ]
        .into_iter()
        .enumerate()
        {
            let bx = rect.x + pad + (i as f32) * (tab_w + 6.0);
            let b_rect = RectF {
                x: bx,
                y,
                w: tab_w,
                h: 30.0,
            };
            let bg = if route == target {
                palette.sidebar_item_selected
            } else {
                palette.control_fill
            };
            let _ = self.fill_rounded(b_rect, 8.0, bg);
            let _ = self.draw_icon(
                icon,
                RectF {
                    x: bx + 8.0,
                    y: y + 7.0,
                    w: 15.0,
                    h: 15.0,
                },
                palette.text_primary,
            );
            self.draw_text(
                label,
                &self.fmt_small,
                RectF {
                    x: bx + 26.0,
                    y: y + 7.0,
                    w: tab_w - 28.0,
                    h: 18.0,
                },
                palette.text_primary,
                false,
            );
            app.hit_boxes.push(HitBox {
                x: b_rect.x,
                y: b_rect.y,
                w: b_rect.w,
                h: b_rect.h,
                action: UiAction::Navigate(target),
            });
        }
        y += 40.0;

        // Sidebar search box
        let search_rect = RectF {
            x: rect.x + pad,
            y,
            w: inner_w,
            h: 30.0,
        };
        let _ = self.fill_rounded(search_rect, 8.0, palette.surface_elevated);
        let border = if app.focus == FocusTarget::SidebarSearch {
            palette.focus_ring
        } else {
            palette.border_default
        };
        let _ = self.stroke_rounded(search_rect, 8.0, border, 1.0);
        let search_label = if app.sidebar_search.is_empty() {
            "Search chats..."
        } else {
            &app.sidebar_search
        };
        let search_col = if app.sidebar_search.is_empty() {
            palette.text_muted
        } else {
            palette.text_primary
        };
        self.draw_text(
            search_label,
            &self.fmt_small,
            RectF {
                x: search_rect.x + 10.0,
                y: y + 7.0,
                w: inner_w - 20.0,
                h: 18.0,
            },
            search_col,
            false,
        );
        app.hit_boxes.push(HitBox {
            x: search_rect.x,
            y: search_rect.y,
            w: search_rect.w,
            h: search_rect.h,
            action: UiAction::FocusInput(FocusTarget::SidebarSearch),
        });
        y += 40.0;

        let footer_h = if footer.is_some_and(|f| f.visible) {
            64.0
        } else {
            12.0
        };
        let list_bottom = rect.y + rect.h - footer_h - 10.0;

        unsafe {
            let clip = D2D_RECT_F {
                left: rect.x,
                top: y,
                right: rect.x + rect.w,
                bottom: list_bottom,
            };
            self.d2d_ctx.PushAxisAlignedClip(&clip, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
        }

        let q = app.sidebar_search.trim().to_ascii_lowercase();
        let mut cy = y - app.sidebar_scroll_y;
        for convo in conversations {
            if !q.is_empty() && !convo.title.to_ascii_lowercase().contains(&q) {
                continue;
            }
            if cy + 32.0 >= y && cy <= list_bottom {
                let row_rect = RectF {
                    x: rect.x + pad,
                    y: cy,
                    w: inner_w,
                    h: 30.0,
                };
                let selected = active_chat_id == Some(convo.id.as_str()) && route == Route::Chat;
                if selected {
                    let _ = self.fill_rounded(row_rect, 8.0, palette.sidebar_item_selected);
                }
                self.draw_text(
                    &convo.title,
                    &self.fmt_small,
                    RectF {
                        x: row_rect.x + 8.0,
                        y: cy + 7.0,
                        w: inner_w - 34.0,
                        h: 18.0,
                    },
                    palette.text_primary,
                    false,
                );
                app.hit_boxes.push(HitBox {
                    x: row_rect.x,
                    y: row_rect.y,
                    w: row_rect.w - 26.0,
                    h: row_rect.h,
                    action: UiAction::SelectChat(convo.id.clone()),
                });
                let del_rect = RectF {
                    x: row_rect.x + row_rect.w - 24.0,
                    y: cy + 5.0,
                    w: 20.0,
                    h: 20.0,
                };
                let _ = self.draw_icon(
                    IconId::Close,
                    RectF {
                        x: del_rect.x + 3.0,
                        y: del_rect.y + 3.0,
                        w: 14.0,
                        h: 14.0,
                    },
                    palette.text_muted,
                );
                app.hit_boxes.push(HitBox {
                    x: del_rect.x,
                    y: del_rect.y,
                    w: del_rect.w,
                    h: del_rect.h,
                    action: UiAction::DeleteChat(convo.id.clone()),
                });
            }
            cy += 34.0;
        }

        unsafe {
            self.d2d_ctx.PopAxisAlignedClip();
        }

        if let Some(ft) = footer
            && ft.visible
        {
            let f_rect = RectF {
                x: rect.x + pad,
                y: rect.y + rect.h - 58.0,
                w: inner_w,
                h: 48.0,
            };
            let _ = self.fill_rounded(f_rect, 10.0, palette.surface_elevated);
            let _ = self.stroke_rounded(f_rect, 10.0, palette.border_default, 1.0);
            self.draw_text(
                &ft.short_label,
                &self.fmt_small,
                RectF {
                    x: f_rect.x + 10.0,
                    y: f_rect.y + 6.0,
                    w: f_rect.w - 42.0,
                    h: 18.0,
                },
                palette.text_primary,
                false,
            );
            self.draw_text(
                &ft.status,
                &self.fmt_small,
                RectF {
                    x: f_rect.x + 10.0,
                    y: f_rect.y + 24.0,
                    w: f_rect.w - 42.0,
                    h: 16.0,
                },
                palette.text_muted,
                false,
            );
            if ft.can_eject {
                let eject_btn = RectF {
                    x: f_rect.x + f_rect.w - 32.0,
                    y: f_rect.y + 10.0,
                    w: 26.0,
                    h: 26.0,
                };
                self.draw_icon_button(app, eject_btn, IconId::Eject, UiAction::EjectModel, palette);
            }
        }
    }

    fn draw_welcome(
        &mut self,
        app: &mut AppController,
        rect: RectF,
        analytics: bool,
        palette: &ThemePalette,
    ) {
        let cx = rect.x + rect.w / 2.0;
        let cy = rect.y + (rect.h / 2.0).max(200.0) - 120.0;
        self.draw_cat(
            app,
            RectF {
                x: cx - 64.0,
                y: cy,
                w: 128.0,
                h: 128.0,
            },
            palette,
        );
        self.draw_text(
            "Welcome to Uzu",
            &self.fmt_hero,
            RectF {
                x: cx - 220.0,
                y: cy + 142.0,
                w: 440.0,
                h: 38.0,
            },
            palette.text_primary,
            true,
        );
        self.draw_text(
            "Private local intelligence running natively with Direct2D and Vulkan.",
            &self.fmt_body,
            RectF {
                x: cx - 240.0,
                y: cy + 186.0,
                w: 480.0,
                h: 24.0,
            },
            palette.text_secondary,
            true,
        );

        let cta = RectF {
            x: cx - 110.0,
            y: cy + 230.0,
            w: 220.0,
            h: 44.0,
        };
        let _ = self.fill_rounded(cta, 22.0, palette.primary);
        self.draw_text(
            "Get started",
            &self.fmt_body_bold,
            RectF {
                x: cta.x,
                y: cta.y + 12.0,
                w: cta.w,
                h: 22.0,
            },
            palette.primary_contrast,
            true,
        );
        app.hit_boxes.push(HitBox {
            x: cta.x,
            y: cta.y,
            w: cta.w,
            h: cta.h,
            action: UiAction::CompleteWelcome,
        });

        let chk = RectF {
            x: cx - 130.0,
            y: cy + 290.0,
            w: 260.0,
            h: 24.0,
        };
        let box_rect = RectF {
            x: chk.x,
            y: chk.y + 3.0,
            w: 18.0,
            h: 18.0,
        };
        let _ = self.fill_rounded(
            box_rect,
            4.0,
            if analytics {
                palette.primary
            } else {
                palette.surface_elevated
            },
        );
        let _ = self.stroke_rounded(box_rect, 4.0, palette.border_strong, 1.0);
        self.draw_text(
            "Share anonymous usage data",
            &self.fmt_small,
            RectF {
                x: chk.x + 26.0,
                y: chk.y + 4.0,
                w: 230.0,
                h: 18.0,
            },
            palette.text_muted,
            false,
        );
        app.hit_boxes.push(HitBox {
            x: chk.x,
            y: chk.y,
            w: chk.w,
            h: chk.h,
            action: UiAction::ToggleWelcomeAnalytics,
        });
    }

    fn draw_chat_workspace(
        &mut self,
        app: &mut AppController,
        rect: RectF,
        active_chat_id: Option<&str>,
        thread: Option<&ChatThreadViewModel>,
        live: Option<&crate::app::LiveStreamDraft>,
        catalog: Option<&CatalogViewModel>,
        selected_model_repo_id: Option<&str>,
        selected_effort: Option<ReasoningEffort>,
        sampling_greedy: bool,
        enable_tools: bool,
        is_generating: bool,
        greeting: Option<(&str, &str)>,
        palette: &ThemePalette,
    ) {
        let composer_h = 114.0
            + if app.pending_attachments.is_empty() {
                0.0
            } else {
                30.0
            };
        let thread_rect = RectF {
            x: rect.x,
            y: rect.y,
            w: rect.w,
            h: (rect.h - composer_h - 16.0).max(80.0),
        };
        app.thread_rect = Some(thread_rect);
        let content_w = (rect.w - 48.0).clamp(280.0, 820.0);
        let content_x = rect.x + (rect.w - content_w) / 2.0;

        if thread.is_none() && live.is_none() {
            let cy = thread_rect.y + (thread_rect.h / 2.0 - 110.0).max(20.0);
            self.draw_cat(
                app,
                RectF {
                    x: rect.x + rect.w / 2.0 - 60.0,
                    y: cy,
                    w: 120.0,
                    h: 120.0,
                },
                palette,
            );
            let (title, sub) =
                greeting.unwrap_or(("Ready when you are", "Everything runs locally on your GPU and CPU."));
            self.draw_text(
                title,
                &self.fmt_hero,
                RectF {
                    x: content_x,
                    y: cy + 132.0,
                    w: content_w,
                    h: 36.0,
                },
                palette.text_primary,
                true,
            );
            self.draw_text(
                sub,
                &self.fmt_body,
                RectF {
                    x: content_x,
                    y: cy + 174.0,
                    w: content_w,
                    h: 24.0,
                },
                palette.text_secondary,
                true,
            );
            let bird_btn = RectF {
                x: rect.x + rect.w / 2.0 - 65.0,
                y: cy + 210.0,
                w: 130.0,
                h: 30.0,
            };
            let _ = self.fill_rounded(bird_btn, 15.0, palette.control_fill);
            self.draw_text(
                "Play Uzu Bird",
                &self.fmt_small,
                RectF {
                    x: bird_btn.x,
                    y: bird_btn.y + 7.0,
                    w: bird_btn.w,
                    h: 18.0,
                },
                palette.text_secondary,
                true,
            );
            app.hit_boxes.push(HitBox {
                x: bird_btn.x,
                y: bird_btn.y,
                w: bird_btn.w,
                h: bird_btn.h,
                action: UiAction::ToggleBirdGame,
            });
        } else {
            unsafe {
                let clip = D2D_RECT_F {
                    left: thread_rect.x,
                    top: thread_rect.y,
                    right: thread_rect.x + thread_rect.w,
                    bottom: thread_rect.y + thread_rect.h,
                };
                self.d2d_ctx.PushAxisAlignedClip(&clip, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
            }

            let mut y = thread_rect.y + 18.0 - app.thread_scroll_y;
            if let Some(t) = thread {
                for msg in &t.messages {
                    if msg.sender == MessageSender::User {
                        let text_h = self.measure_text_height(&msg.text, &self.fmt_body, content_w * 0.72).max(20.0);
                        let bw =
                            (self.measure_text_width(&msg.text, &self.fmt_body) + 28.0).min(content_w * 0.76).max(64.0);
                        let bubble = RectF {
                            x: content_x + content_w - bw,
                            y,
                            w: bw,
                            h: text_h + 18.0,
                        };
                        let _ = self.fill_rounded(bubble, 16.0, palette.user_bubble);
                        self.draw_text(
                            &msg.text,
                            &self.fmt_body,
                            RectF {
                                x: bubble.x + 14.0,
                                y: bubble.y + 9.0,
                                w: bubble.w - 28.0,
                                h: text_h,
                            },
                            palette.user_bubble_text,
                            false,
                        );
                        y += bubble.h + 14.0;
                    } else {
                        if let Some(reasoning) = &msg.reasoning_text
                            && !reasoning.trim().is_empty()
                        {
                            let expanded = app.expanded_reasoning.contains(&msg.id);
                            let acc_rect = RectF {
                                x: content_x,
                                y,
                                w: content_w,
                                h: 30.0,
                            };
                            let _ = self.fill_rounded(acc_rect, 8.0, palette.surface_secondary);
                            let label = if expanded {
                                "Reasoning (click to hide)"
                            } else {
                                "Reasoning (click to show)"
                            };
                            self.draw_text(
                                label,
                                &self.fmt_small,
                                RectF {
                                    x: acc_rect.x + 10.0,
                                    y: acc_rect.y + 7.0,
                                    w: acc_rect.w - 20.0,
                                    h: 18.0,
                                },
                                palette.text_secondary,
                                false,
                            );
                            app.hit_boxes.push(HitBox {
                                x: acc_rect.x,
                                y: acc_rect.y,
                                w: acc_rect.w,
                                h: acc_rect.h,
                                action: UiAction::ToggleReasoningExpanded(msg.id.clone()),
                            });
                            y += 34.0;
                            if expanded {
                                let rh = self.measure_text_height(reasoning, &self.fmt_small, content_w - 20.0);
                                let box_r = RectF {
                                    x: content_x,
                                    y,
                                    w: content_w,
                                    h: rh + 16.0,
                                };
                                let _ = self.fill_rounded(box_r, 8.0, palette.surface_soft);
                                self.draw_text(
                                    reasoning,
                                    &self.fmt_small,
                                    RectF {
                                        x: box_r.x + 10.0,
                                        y: box_r.y + 8.0,
                                        w: box_r.w - 20.0,
                                        h: rh,
                                    },
                                    palette.text_secondary,
                                    false,
                                );
                                y += box_r.h + 8.0;
                            }
                        }

                        for item in &msg.transcript {
                            match item {
                                TranscriptItem::Chart {
                                    chart,
                                } => {
                                    let ch = 220.0;
                                    self.draw_chart(
                                        chart,
                                        RectF {
                                            x: content_x,
                                            y,
                                            w: content_w,
                                            h: ch,
                                        },
                                        palette,
                                    );
                                    y += ch + 10.0;
                                },
                                TranscriptItem::ToolCall {
                                    name,
                                    called,
                                    failed,
                                } => {
                                    let status = if *failed {
                                        "failed"
                                    } else if *called {
                                        "done"
                                    } else {
                                        "running"
                                    };
                                    let card = RectF {
                                        x: content_x,
                                        y,
                                        w: content_w,
                                        h: 28.0,
                                    };
                                    let _ = self.fill_rounded(card, 8.0, palette.surface_soft);
                                    self.draw_text(
                                        &format!("Tool: {name} ({status})"),
                                        &self.fmt_small,
                                        RectF {
                                            x: card.x + 10.0,
                                            y: card.y + 6.0,
                                            w: card.w - 20.0,
                                            h: 16.0,
                                        },
                                        palette.text_muted,
                                        false,
                                    );
                                    y += 34.0;
                                },
                                _ => {},
                            }
                        }

                        if !msg.text.is_empty() {
                            y = self.draw_markdown_blocks(app, &msg.document.blocks, content_x, y, content_w, palette);
                        }

                        if let Some(err) = &msg.error {
                            self.draw_text(
                                err,
                                &self.fmt_small,
                                RectF {
                                    x: content_x,
                                    y,
                                    w: content_w,
                                    h: 20.0,
                                },
                                palette.danger,
                                false,
                            );
                            y += 22.0;
                        }

                        // Stats + version switcher row
                        let stats_label = msg
                            .stats
                            .as_ref()
                            .map(|s| {
                                format!(
                                    "{:.1} tok/s • {} tok",
                                    s.generate_stats.tokens_per_second, s.total_stats.tokens_count_output
                                )
                            })
                            .unwrap_or_default();
                        self.draw_text(
                            &stats_label,
                            &self.fmt_small,
                            RectF {
                                x: content_x,
                                y,
                                w: 280.0,
                                h: 18.0,
                            },
                            palette.text_muted,
                            false,
                        );

                        let mut ax = content_x + content_w - 26.0;
                        let regen = RectF {
                            x: ax,
                            y: y - 2.0,
                            w: 24.0,
                            h: 22.0,
                        };
                        self.draw_icon_button(
                            app,
                            regen,
                            IconId::RotateCw,
                            UiAction::RegenerateMessage(Some(msg.id.clone())),
                            palette,
                        );
                        if msg.version_count > 1 {
                            ax -= 90.0;
                            let prev_btn = RectF {
                                x: ax,
                                y: y - 2.0,
                                w: 22.0,
                                h: 22.0,
                            };
                            let next_btn = RectF {
                                x: ax + 62.0,
                                y: y - 2.0,
                                w: 22.0,
                                h: 22.0,
                            };
                            self.draw_text("<", &self.fmt_small, prev_btn, palette.text_secondary, true);
                            self.draw_text(
                                &format!("{}/{}", msg.version_index + 1, msg.version_count),
                                &self.fmt_small,
                                RectF {
                                    x: ax + 22.0,
                                    y,
                                    w: 40.0,
                                    h: 18.0,
                                },
                                palette.text_muted,
                                true,
                            );
                            self.draw_text(">", &self.fmt_small, next_btn, palette.text_secondary, true);
                            if msg.version_index > 0 {
                                app.hit_boxes.push(HitBox {
                                    x: prev_btn.x,
                                    y: prev_btn.y,
                                    w: prev_btn.w,
                                    h: prev_btn.h,
                                    action: UiAction::SelectMessageVersion {
                                        message_id: msg.id.clone(),
                                        version_index: msg.version_index - 1,
                                    },
                                });
                            }
                            if msg.version_index + 1 < msg.version_count {
                                app.hit_boxes.push(HitBox {
                                    x: next_btn.x,
                                    y: next_btn.y,
                                    w: next_btn.w,
                                    h: next_btn.h,
                                    action: UiAction::SelectMessageVersion {
                                        message_id: msg.id.clone(),
                                        version_index: msg.version_index + 1,
                                    },
                                });
                            }
                        }
                        y += 28.0;
                    }
                }
            }

            if let Some(stream) = live
                && Some(stream.chat_id.as_str()) == active_chat_id
            {
                if !stream.items.is_empty() {
                    for item in &stream.items {
                        match item {
                            TranscriptItem::Thinking {
                                text,
                                ..
                            } => {
                                let rh = self.measure_text_height(text, &self.fmt_small, content_w - 20.0);
                                let box_r = RectF {
                                    x: content_x,
                                    y,
                                    w: content_w,
                                    h: rh + 16.0,
                                };
                                let _ = self.fill_rounded(box_r, 8.0, palette.surface_soft);
                                self.draw_text(
                                    text,
                                    &self.fmt_small,
                                    RectF {
                                        x: box_r.x + 10.0,
                                        y: box_r.y + 8.0,
                                        w: box_r.w - 20.0,
                                        h: rh,
                                    },
                                    palette.text_secondary,
                                    false,
                                );
                                y += box_r.h + 8.0;
                            },
                            TranscriptItem::Text {
                                text,
                            } => {
                                let doc = parse_markdown(text);
                                y = self.draw_markdown_blocks(app, &doc.blocks, content_x, y, content_w, palette);
                            },
                            TranscriptItem::Chart {
                                chart,
                            } => {
                                self.draw_chart(
                                    chart,
                                    RectF {
                                        x: content_x,
                                        y,
                                        w: content_w,
                                        h: 220.0,
                                    },
                                    palette,
                                );
                                y += 230.0;
                            },
                            TranscriptItem::ToolCall {
                                name,
                                ..
                            } => {
                                self.draw_text(
                                    &format!("Running {name}..."),
                                    &self.fmt_small,
                                    RectF {
                                        x: content_x,
                                        y,
                                        w: content_w,
                                        h: 18.0,
                                    },
                                    palette.text_muted,
                                    false,
                                );
                                y += 22.0;
                            },
                        }
                    }
                } else if !stream.text.is_empty() {
                    let doc = parse_markdown(&stream.text);
                    y = self.draw_markdown_blocks(app, &doc.blocks, content_x, y, content_w, palette);
                }
            }
            let _ = y;

            unsafe {
                self.d2d_ctx.PopAxisAlignedClip();
            }
        }

        // Composer card
        let comp_rect = RectF {
            x: content_x,
            y: rect.y + rect.h - composer_h - 10.0,
            w: content_w,
            h: composer_h,
        };
        let _ = self.fill_rounded(comp_rect, 20.0, palette.surface_elevated);
        let c_border = if app.focus == FocusTarget::Composer {
            palette.focus_ring
        } else {
            palette.border_default
        };
        let _ = self.stroke_rounded(comp_rect, 20.0, c_border, 1.2);

        let mut inner_y = comp_rect.y + 10.0;
        if !app.pending_attachments.is_empty() {
            let mut ax = comp_rect.x + 12.0;
            for (hash, label) in app.pending_attachments.clone() {
                let chip = RectF {
                    x: ax,
                    y: inner_y,
                    w: 120.0,
                    h: 24.0,
                };
                let _ = self.fill_rounded(chip, 12.0, palette.control_fill);
                self.draw_text(
                    &format!("{label} ×"),
                    &self.fmt_small,
                    RectF {
                        x: chip.x + 8.0,
                        y: chip.y + 4.0,
                        w: chip.w - 16.0,
                        h: 16.0,
                    },
                    palette.text_primary,
                    false,
                );
                app.hit_boxes.push(HitBox {
                    x: chip.x,
                    y: chip.y,
                    w: chip.w,
                    h: chip.h,
                    action: UiAction::RemoveAttachment(hash),
                });
                ax += 126.0;
            }
            inner_y += 28.0;
        }

        let input_rect = RectF {
            x: comp_rect.x + 14.0,
            y: inner_y,
            w: comp_rect.w - 28.0,
            h: 52.0,
        };
        let prompt_str = if app.composer_text.is_empty() {
            "Ask anything (Enter to send, Shift+Enter for newline)..."
        } else {
            &app.composer_text
        };
        let prompt_col = if app.composer_text.is_empty() {
            palette.text_muted
        } else {
            palette.text_primary
        };
        self.draw_text(prompt_str, &self.fmt_body, input_rect, prompt_col, false);
        app.hit_boxes.push(HitBox {
            x: input_rect.x,
            y: input_rect.y,
            w: input_rect.w,
            h: input_rect.h,
            action: UiAction::FocusInput(FocusTarget::Composer),
        });

        let bar_y = comp_rect.y + comp_rect.h - 40.0;
        let plus_btn = RectF {
            x: comp_rect.x + 12.0,
            y: bar_y + 2.0,
            w: 28.0,
            h: 28.0,
        };
        self.draw_icon_button(app, plus_btn, IconId::Plus, UiAction::PickAttachment, palette);

        let model_label = selected_model_repo_id
            .and_then(|id| catalog.and_then(|c| c.rows.iter().find(|r| r.model.repo_id == id)))
            .map(|r| {
                let split = split_model_name(&r.model.name);
                match split.variant {
                    Some(v) => format!("{} {v}", split.base),
                    None => split.base,
                }
            })
            .unwrap_or_else(|| "Select model".to_string());
        let model_pill = RectF {
            x: comp_rect.x + 48.0,
            y: bar_y + 2.0,
            w: 210.0,
            h: 28.0,
        };
        let _ = self.fill_rounded(model_pill, 14.0, palette.control_fill);
        self.draw_text(
            &model_label,
            &self.fmt_small,
            RectF {
                x: model_pill.x + 12.0,
                y: model_pill.y + 6.0,
                w: model_pill.w - 24.0,
                h: 16.0,
            },
            palette.text_primary,
            false,
        );
        app.hit_boxes.push(HitBox {
            x: model_pill.x,
            y: model_pill.y,
            w: model_pill.w,
            h: model_pill.h,
            action: UiAction::ToggleModelPicker,
        });

        let zap_btn = RectF {
            x: model_pill.x + model_pill.w + 8.0,
            y: bar_y + 2.0,
            w: 28.0,
            h: 28.0,
        };
        self.draw_icon_button(app, zap_btn, IconId::Zap, UiAction::ToggleSamplingPopover, palette);

        let send_btn = RectF {
            x: comp_rect.x + comp_rect.w - 42.0,
            y: bar_y,
            w: 32.0,
            h: 32.0,
        };
        let _ = self.fill_rounded(send_btn, 16.0, palette.primary);
        let _ = self.draw_icon(
            if is_generating {
                IconId::StopSquare
            } else {
                IconId::ArrowUp
            },
            RectF {
                x: send_btn.x + 8.0,
                y: send_btn.y + 8.0,
                w: 16.0,
                h: 16.0,
            },
            palette.primary_contrast,
        );
        app.hit_boxes.push(HitBox {
            x: send_btn.x,
            y: send_btn.y,
            w: send_btn.w,
            h: send_btn.h,
            action: UiAction::SendOrStop,
        });

        // Popovers above composer
        if app.show_model_picker
            && let Some(cat) = catalog
        {
            let rows: Vec<_> = cat.rows.iter().filter(|r| r.model.is_ready).take(8).collect();
            let ph = (rows.len().max(1) as f32) * 32.0 + 16.0;
            let pop = RectF {
                x: model_pill.x,
                y: comp_rect.y - ph - 8.0,
                w: 290.0,
                h: ph,
            };
            let _ = self.fill_rounded(pop, 12.0, palette.surface_popover);
            let _ = self.stroke_rounded(pop, 12.0, palette.border_strong, 1.0);
            if rows.is_empty() {
                self.draw_text(
                    "No models downloaded yet.",
                    &self.fmt_small,
                    RectF {
                        x: pop.x + 12.0,
                        y: pop.y + 12.0,
                        w: pop.w - 24.0,
                        h: 20.0,
                    },
                    palette.text_muted,
                    false,
                );
            } else {
                for (i, r) in rows.iter().enumerate() {
                    let rr = RectF {
                        x: pop.x + 8.0,
                        y: pop.y + 8.0 + (i as f32) * 32.0,
                        w: pop.w - 16.0,
                        h: 28.0,
                    };
                    if selected_model_repo_id == Some(r.model.repo_id.as_str()) {
                        let _ = self.fill_rounded(rr, 8.0, palette.sidebar_item_selected);
                    }
                    self.draw_text(
                        &r.model.short_name,
                        &self.fmt_small,
                        RectF {
                            x: rr.x + 8.0,
                            y: rr.y + 6.0,
                            w: rr.w - 16.0,
                            h: 16.0,
                        },
                        palette.text_primary,
                        false,
                    );
                    app.hit_boxes.push(HitBox {
                        x: rr.x,
                        y: rr.y,
                        w: rr.w,
                        h: rr.h,
                        action: UiAction::SelectModel(r.model.repo_id.clone()),
                    });
                }
            }
        }

        if app.show_sampling_popover {
            let options = app.active_reasoning_options();
            let pop = RectF {
                x: zap_btn.x,
                y: comp_rect.y - 168.0,
                w: 300.0,
                h: 160.0,
            };
            let _ = self.fill_rounded(pop, 12.0, palette.surface_popover);
            let _ = self.stroke_rounded(pop, 12.0, palette.border_strong, 1.0);
            self.draw_text(
                "Thinking & Sampling",
                &self.fmt_small,
                RectF {
                    x: pop.x + 12.0,
                    y: pop.y + 10.0,
                    w: pop.w - 24.0,
                    h: 18.0,
                },
                palette.text_primary,
                false,
            );

            let mut ox = pop.x + 12.0;
            for (eff, lbl) in options.into_iter().take(4) {
                let chip = RectF {
                    x: ox,
                    y: pop.y + 36.0,
                    w: 64.0,
                    h: 26.0,
                };
                let active = selected_effort == Some(eff);
                let _ = self.fill_rounded(
                    chip,
                    8.0,
                    if active {
                        palette.primary
                    } else {
                        palette.control_fill
                    },
                );
                self.draw_text(
                    lbl,
                    &self.fmt_small,
                    RectF {
                        x: chip.x + 4.0,
                        y: chip.y + 5.0,
                        w: chip.w - 8.0,
                        h: 16.0,
                    },
                    if active {
                        palette.primary_contrast
                    } else {
                        palette.text_primary
                    },
                    true,
                );
                app.hit_boxes.push(HitBox {
                    x: chip.x,
                    y: chip.y,
                    w: chip.w,
                    h: chip.h,
                    action: UiAction::SelectReasoningEffort(Some(eff)),
                });
                ox += 68.0;
            }

            let def_chip = RectF {
                x: pop.x + 12.0,
                y: pop.y + 74.0,
                w: 120.0,
                h: 28.0,
            };
            let gr_chip = RectF {
                x: pop.x + 140.0,
                y: pop.y + 74.0,
                w: 120.0,
                h: 28.0,
            };
            let _ = self.fill_rounded(
                def_chip,
                8.0,
                if !sampling_greedy {
                    palette.primary
                } else {
                    palette.control_fill
                },
            );
            let _ = self.fill_rounded(
                gr_chip,
                8.0,
                if sampling_greedy {
                    palette.primary
                } else {
                    palette.control_fill
                },
            );
            self.draw_text(
                "Default",
                &self.fmt_small,
                RectF {
                    x: def_chip.x,
                    y: def_chip.y + 6.0,
                    w: def_chip.w,
                    h: 16.0,
                },
                if !sampling_greedy {
                    palette.primary_contrast
                } else {
                    palette.text_primary
                },
                true,
            );
            self.draw_text(
                "Greedy",
                &self.fmt_small,
                RectF {
                    x: gr_chip.x,
                    y: gr_chip.y + 6.0,
                    w: gr_chip.w,
                    h: 16.0,
                },
                if sampling_greedy {
                    palette.primary_contrast
                } else {
                    palette.text_primary
                },
                true,
            );
            app.hit_boxes.push(HitBox {
                x: def_chip.x,
                y: def_chip.y,
                w: def_chip.w,
                h: def_chip.h,
                action: UiAction::SetSamplingGreedy(false),
            });
            app.hit_boxes.push(HitBox {
                x: gr_chip.x,
                y: gr_chip.y,
                w: gr_chip.w,
                h: gr_chip.h,
                action: UiAction::SetSamplingGreedy(true),
            });

            let tools_btn = RectF {
                x: pop.x + 12.0,
                y: pop.y + 114.0,
                w: pop.w - 24.0,
                h: 30.0,
            };
            let _ = self.fill_rounded(tools_btn, 8.0, palette.control_fill);
            let tools_lbl = if enable_tools {
                "Tools: Enabled (Date, Chart, Naming)"
            } else {
                "Tools: Disabled"
            };
            self.draw_text(
                tools_lbl,
                &self.fmt_small,
                RectF {
                    x: tools_btn.x + 10.0,
                    y: tools_btn.y + 7.0,
                    w: tools_btn.w - 20.0,
                    h: 16.0,
                },
                palette.text_primary,
                false,
            );
            app.hit_boxes.push(HitBox {
                x: tools_btn.x,
                y: tools_btn.y,
                w: tools_btn.w,
                h: tools_btn.h,
                action: UiAction::ToggleTools,
            });
        }
    }

    fn draw_models_view(
        &mut self,
        app: &mut AppController,
        rect: RectF,
        catalog: Option<&CatalogViewModel>,
        selected_repo_id: Option<&str>,
        palette: &ThemePalette,
    ) {
        let content_w = (rect.w - 48.0).clamp(320.0, 860.0);
        let content_x = rect.x + (rect.w - content_w) / 2.0;

        let search_rect = RectF {
            x: content_x,
            y: rect.y + 14.0,
            w: content_w - 44.0,
            h: 34.0,
        };
        let _ = self.fill_rounded(search_rect, 10.0, palette.surface_elevated);
        let _ = self.stroke_rounded(
            search_rect,
            10.0,
            if app.focus == FocusTarget::ModelsSearch {
                palette.focus_ring
            } else {
                palette.border_default
            },
            1.0,
        );
        let s_text = if app.models_search.is_empty() {
            "Filter models..."
        } else {
            &app.models_search
        };
        self.draw_text(
            s_text,
            &self.fmt_small,
            RectF {
                x: search_rect.x + 12.0,
                y: search_rect.y + 9.0,
                w: search_rect.w - 24.0,
                h: 18.0,
            },
            if app.models_search.is_empty() {
                palette.text_muted
            } else {
                palette.text_primary
            },
            false,
        );
        app.hit_boxes.push(HitBox {
            x: search_rect.x,
            y: search_rect.y,
            w: search_rect.w,
            h: search_rect.h,
            action: UiAction::FocusInput(FocusTarget::ModelsSearch),
        });

        let refresh_btn = RectF {
            x: search_rect.x + search_rect.w + 8.0,
            y: rect.y + 15.0,
            w: 32.0,
            h: 32.0,
        };
        self.draw_icon_button(app, refresh_btn, IconId::RotateCw, UiAction::RefreshCatalog, palette);

        let list_y = rect.y + 60.0;
        unsafe {
            let clip = D2D_RECT_F {
                left: rect.x,
                top: list_y,
                right: rect.x + rect.w,
                bottom: rect.y + rect.h,
            };
            self.d2d_ctx.PushAxisAlignedClip(&clip, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
        }

        let q = app.models_search.trim().to_ascii_lowercase();
        let mut y = list_y - app.models_scroll_y;
        if let Some(cat) = catalog {
            for row in &cat.rows {
                let family = extract_family(&row.model.name);
                if !q.is_empty()
                    && !row.model.name.to_ascii_lowercase().contains(&q)
                    && !family.to_ascii_lowercase().contains(&q)
                {
                    continue;
                }
                if y + 66.0 >= list_y && y <= rect.y + rect.h {
                    let card = RectF {
                        x: content_x,
                        y,
                        w: content_w,
                        h: 62.0,
                    };
                    let is_selected = selected_repo_id == Some(row.model.repo_id.as_str());
                    let _ = self.fill_rounded(card, 12.0, palette.surface_elevated);
                    let _ = self.stroke_rounded(
                        card,
                        12.0,
                        if is_selected {
                            palette.primary
                        } else {
                            palette.border_default
                        },
                        if is_selected {
                            1.5
                        } else {
                            1.0
                        },
                    );

                    self.draw_text(
                        &row.model.short_name,
                        &self.fmt_body_bold,
                        RectF {
                            x: card.x + 14.0,
                            y: y + 10.0,
                            w: card.w - 140.0,
                            h: 20.0,
                        },
                        palette.text_primary,
                        false,
                    );
                    let sub = format!("{} • {}", row.model.vendor, row.size_label.as_deref().unwrap_or("Local"));
                    self.draw_text(
                        &sub,
                        &self.fmt_small,
                        RectF {
                            x: card.x + 14.0,
                            y: y + 34.0,
                            w: card.w - 140.0,
                            h: 16.0,
                        },
                        palette.text_muted,
                        false,
                    );

                    if row.model.is_ready {
                        app.hit_boxes.push(HitBox {
                            x: card.x,
                            y: card.y,
                            w: card.w - 84.0,
                            h: card.h,
                            action: UiAction::SelectModel(row.model.repo_id.clone()),
                        });
                    }

                    let act_rect = RectF {
                        x: card.x + card.w - 76.0,
                        y: y + 17.0,
                        w: 28.0,
                        h: 28.0,
                    };
                    match row.model.download_phase {
                        DownloadPhaseKind::Downloaded => {
                            let _ = self.draw_icon(IconId::CircleCheck, act_rect, palette.success_strong);
                            if row.model.is_downloadable {
                                let del_btn = RectF {
                                    x: card.x + card.w - 40.0,
                                    y: y + 17.0,
                                    w: 28.0,
                                    h: 28.0,
                                };
                                self.draw_icon_button(
                                    app,
                                    del_btn,
                                    IconId::Close,
                                    UiAction::DownloadAction {
                                        repo_id: row.model.repo_id.clone(),
                                        command: DownloadCommand::Delete,
                                    },
                                    palette,
                                );
                            }
                        },
                        DownloadPhaseKind::Downloading | DownloadPhaseKind::Initializing => {
                            let frac = if row.model.total_bytes > 0 {
                                (row.model.downloaded_bytes as f32 / row.model.total_bytes as f32).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let bar_bg = RectF {
                                x: card.x + 14.0,
                                y: y + 54.0,
                                w: card.w - 100.0,
                                h: 4.0,
                            };
                            let _ = self.fill_rounded(bar_bg, 2.0, palette.slider_track);
                            let _ = self.fill_rounded(
                                RectF {
                                    x: bar_bg.x,
                                    y: bar_bg.y,
                                    w: bar_bg.w * frac,
                                    h: 4.0,
                                },
                                2.0,
                                palette.progress,
                            );
                            self.draw_icon_button(
                                app,
                                act_rect,
                                IconId::Pause,
                                UiAction::DownloadAction {
                                    repo_id: row.model.repo_id.clone(),
                                    command: DownloadCommand::Pause,
                                },
                                palette,
                            );
                        },
                        _ => {
                            self.draw_icon_button(
                                app,
                                act_rect,
                                IconId::Download,
                                UiAction::DownloadAction {
                                    repo_id: row.model.repo_id.clone(),
                                    command: DownloadCommand::Resume,
                                },
                                palette,
                            );
                        },
                    }
                }
                y += 70.0;
            }
        }

        unsafe {
            self.d2d_ctx.PopAxisAlignedClip();
        }
    }

    fn draw_settings_view(
        &mut self,
        app: &mut AppController,
        rect: RectF,
        settings: &SettingsViewModel,
        preview: Option<&CleanupPreview>,
        palette: &ThemePalette,
    ) {
        let content_w = (rect.w - 48.0).clamp(320.0, 760.0);
        let content_x = rect.x + (rect.w - content_w) / 2.0;

        unsafe {
            let clip = D2D_RECT_F {
                left: rect.x,
                top: rect.y,
                right: rect.x + rect.w,
                bottom: rect.y + rect.h,
            };
            self.d2d_ctx.PushAxisAlignedClip(&clip, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
        }

        let mut y = rect.y + 18.0 - app.settings_scroll_y;
        self.draw_text(
            "Settings",
            &self.fmt_hero,
            RectF {
                x: content_x,
                y,
                w: content_w,
                h: 36.0,
            },
            palette.text_primary,
            false,
        );
        y += 48.0;

        self.draw_text(
            "Appearance",
            &self.fmt_title,
            RectF {
                x: content_x,
                y,
                w: content_w,
                h: 24.0,
            },
            palette.text_primary,
            false,
        );
        y += 30.0;
        for (i, (label, mode)) in
            [("System", ThemeMode::System), ("Light", ThemeMode::Light), ("Dark", ThemeMode::Dark)]
                .into_iter()
                .enumerate()
        {
            let btn = RectF {
                x: content_x + (i as f32) * 98.0,
                y,
                w: 90.0,
                h: 32.0,
            };
            let active = settings.theme == mode;
            let _ = self.fill_rounded(
                btn,
                8.0,
                if active {
                    palette.primary
                } else {
                    palette.control_fill
                },
            );
            self.draw_text(
                label,
                &self.fmt_small,
                RectF {
                    x: btn.x,
                    y: btn.y + 8.0,
                    w: btn.w,
                    h: 16.0,
                },
                if active {
                    palette.primary_contrast
                } else {
                    palette.text_primary
                },
                true,
            );
            app.hit_boxes.push(HitBox {
                x: btn.x,
                y: btn.y,
                w: btn.w,
                h: btn.h,
                action: UiAction::SetTheme(mode),
            });
        }
        y += 46.0;

        self.draw_text(
            &format!("Interface Zoom: {:.0}%", settings.zoom * 100.0),
            &self.fmt_title,
            RectF {
                x: content_x,
                y,
                w: content_w,
                h: 24.0,
            },
            palette.text_primary,
            false,
        );
        y += 30.0;
        for (i, (label, step)) in [("Zoom -", ZoomStep::Out), ("Reset 100%", ZoomStep::Reset), ("Zoom +", ZoomStep::In)]
            .into_iter()
            .enumerate()
        {
            let btn = RectF {
                x: content_x + (i as f32) * 106.0,
                y,
                w: 98.0,
                h: 30.0,
            };
            let _ = self.fill_rounded(btn, 8.0, palette.control_fill);
            self.draw_text(
                label,
                &self.fmt_small,
                RectF {
                    x: btn.x,
                    y: btn.y + 7.0,
                    w: btn.w,
                    h: 16.0,
                },
                palette.text_primary,
                true,
            );
            app.hit_boxes.push(HitBox {
                x: btn.x,
                y: btn.y,
                w: btn.w,
                h: btn.h,
                action: UiAction::StepZoom(step),
            });
        }
        y += 46.0;

        let analytics_btn = RectF {
            x: content_x,
            y,
            w: 280.0,
            h: 32.0,
        };
        let _ = self.fill_rounded(analytics_btn, 8.0, palette.control_fill);
        self.draw_text(
            &format!(
                "Anonymous Usage Analytics: {}",
                if settings.analytics_enabled {
                    "On"
                } else {
                    "Off"
                }
            ),
            &self.fmt_small,
            RectF {
                x: analytics_btn.x + 12.0,
                y: analytics_btn.y + 8.0,
                w: analytics_btn.w - 24.0,
                h: 16.0,
            },
            palette.text_primary,
            false,
        );
        app.hit_boxes.push(HitBox {
            x: analytics_btn.x,
            y: analytics_btn.y,
            w: analytics_btn.w,
            h: analytics_btn.h,
            action: UiAction::ToggleAnalytics,
        });
        y += 44.0;

        let eject_btn = RectF {
            x: content_x,
            y,
            w: 240.0,
            h: 32.0,
        };
        let _ = self.fill_rounded(eject_btn, 8.0, palette.control_fill);
        self.draw_text(
            &format!(
                "Auto-Eject: {} ({} min)",
                if settings.auto_eject_enabled {
                    "On"
                } else {
                    "Off"
                },
                settings.auto_eject_minutes.round() as i32
            ),
            &self.fmt_small,
            RectF {
                x: eject_btn.x + 12.0,
                y: eject_btn.y + 8.0,
                w: eject_btn.w - 24.0,
                h: 16.0,
            },
            palette.text_primary,
            false,
        );
        app.hit_boxes.push(HitBox {
            x: eject_btn.x,
            y: eject_btn.y,
            w: eject_btn.w,
            h: eject_btn.h,
            action: UiAction::ToggleAutoEject,
        });

        let minus_min = RectF {
            x: content_x + 250.0,
            y,
            w: 36.0,
            h: 32.0,
        };
        let plus_min = RectF {
            x: content_x + 292.0,
            y,
            w: 36.0,
            h: 32.0,
        };
        let _ = self.fill_rounded(minus_min, 8.0, palette.control_fill);
        let _ = self.fill_rounded(plus_min, 8.0, palette.control_fill);
        self.draw_text(
            "-5m",
            &self.fmt_small,
            RectF {
                x: minus_min.x,
                y: minus_min.y + 8.0,
                w: minus_min.w,
                h: 16.0,
            },
            palette.text_primary,
            true,
        );
        self.draw_text(
            "+5m",
            &self.fmt_small,
            RectF {
                x: plus_min.x,
                y: plus_min.y + 8.0,
                w: plus_min.w,
                h: 16.0,
            },
            palette.text_primary,
            true,
        );
        app.hit_boxes.push(HitBox {
            x: minus_min.x,
            y: minus_min.y,
            w: minus_min.w,
            h: minus_min.h,
            action: UiAction::StepAutoEjectMinutes(-5),
        });
        app.hit_boxes.push(HitBox {
            x: plus_min.x,
            y: plus_min.y,
            w: plus_min.w,
            h: plus_min.h,
            action: UiAction::StepAutoEjectMinutes(5),
        });
        y += 46.0;

        self.draw_text(
            "Global System Instructions",
            &self.fmt_title,
            RectF {
                x: content_x,
                y,
                w: content_w,
                h: 24.0,
            },
            palette.text_primary,
            false,
        );
        y += 28.0;
        let inst_box = RectF {
            x: content_x,
            y,
            w: content_w,
            h: 80.0,
        };
        let _ = self.fill_rounded(inst_box, 10.0, palette.surface_elevated);
        let _ = self.stroke_rounded(
            inst_box,
            10.0,
            if app.focus == FocusTarget::GlobalInstructions {
                palette.focus_ring
            } else {
                palette.border_default
            },
            1.0,
        );
        let inst_lbl = if app.instructions_draft.is_empty() {
            "Click to edit system instructions..."
        } else {
            &app.instructions_draft
        };
        self.draw_text(
            inst_lbl,
            &self.fmt_small,
            RectF {
                x: inst_box.x + 12.0,
                y: inst_box.y + 10.0,
                w: inst_box.w - 24.0,
                h: 60.0,
            },
            palette.text_primary,
            false,
        );
        app.hit_boxes.push(HitBox {
            x: inst_box.x,
            y: inst_box.y,
            w: inst_box.w,
            h: inst_box.h,
            action: UiAction::FocusInput(FocusTarget::GlobalInstructions),
        });
        y += 88.0;

        let save_inst = RectF {
            x: content_x,
            y,
            w: 140.0,
            h: 32.0,
        };
        let _ = self.fill_rounded(save_inst, 8.0, palette.primary);
        self.draw_text(
            "Save Instructions",
            &self.fmt_small,
            RectF {
                x: save_inst.x,
                y: save_inst.y + 8.0,
                w: save_inst.w,
                h: 16.0,
            },
            palette.primary_contrast,
            true,
        );
        app.hit_boxes.push(HitBox {
            x: save_inst.x,
            y: save_inst.y,
            w: save_inst.w,
            h: save_inst.h,
            action: UiAction::SaveGlobalInstructions,
        });
        y += 48.0;

        self.draw_text(
            "Storage & Export",
            &self.fmt_title,
            RectF {
                x: content_x,
                y,
                w: content_w,
                h: 24.0,
            },
            palette.text_primary,
            false,
        );
        y += 28.0;
        if let Some(prev) = preview {
            let summary = format!(
                "Chats: {} ({}) • Models: {} ({}) • Logs: {}",
                prev.dialogs.count,
                format_bytes(prev.dialogs.size_bytes),
                prev.models.count,
                format_bytes(prev.models.size_bytes),
                format_bytes(prev.logs_size_bytes),
            );
            self.draw_text(
                &summary,
                &self.fmt_small,
                RectF {
                    x: content_x,
                    y,
                    w: content_w,
                    h: 20.0,
                },
                palette.text_secondary,
                false,
            );
            y += 26.0;
        }
        for (i, (label, act)) in [
            ("Export Chats ZIP", UiAction::ExportChatsZip),
            ("Export Logs", UiAction::ExportLogsFile),
            (
                "Clear All Cached Data",
                UiAction::ExecuteCleanup(vec![
                    CleanupCategory::Dialogs,
                    CleanupCategory::Models,
                    CleanupCategory::Logs,
                ]),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let btn = RectF {
                x: content_x + (i as f32) * 158.0,
                y,
                w: 150.0,
                h: 32.0,
            };
            let _ = self.fill_rounded(btn, 8.0, palette.control_fill);
            self.draw_text(
                label,
                &self.fmt_small,
                RectF {
                    x: btn.x + 6.0,
                    y: btn.y + 8.0,
                    w: btn.w - 12.0,
                    h: 16.0,
                },
                palette.text_primary,
                true,
            );
            app.hit_boxes.push(HitBox {
                x: btn.x,
                y: btn.y,
                w: btn.w,
                h: btn.h,
                action: act,
            });
        }

        unsafe {
            self.d2d_ctx.PopAxisAlignedClip();
        }
    }

    fn draw_cat(
        &mut self,
        app: &mut AppController,
        rect: RectF,
        palette: &ThemePalette,
    ) {
        app.cat_rect = Some(rect);
        let cat_settings = app.cat_settings.for_size(rect.w.min(rect.h));
        let frame = build_render_frame(app.cat_animator.face(), &cat_settings);
        let scale = rect.w.min(rect.h) / frame.view_box_size.max(1.0);
        let half = frame.view_box_size / 2.0;

        let pet_shift_x = app.last_pet_transform.shift_x;
        let pet_buzz_y = app.last_pet_transform.buzz_y;
        let pet_scale = app.last_pet_transform.scale;
        let pet_angle = app.last_pet_transform.angle_deg;

        let base_tx = matrix_scale(scale, scale, 0.0, 0.0);
        let shift_tx = matrix_translate(
            rect.x + (frame.translate_x + pet_shift_x) * scale,
            rect.y + (frame.translate_y + pet_buzz_y) * scale,
        );
        let rot_tx = matrix_rotate(frame.tilt_deg + pet_angle, half, half);
        let p_scale_tx = matrix_scale(pet_scale, pet_scale, half, half);
        let world_tx = mul_matrix(mul_matrix(p_scale_tx, rot_tx), mul_matrix(base_tx, shift_tx));

        let tone_color = |tone: CatPaintTone| match tone {
            CatPaintTone::Ink => palette.text_primary,
            CatPaintTone::Paper => palette.background,
        };

        for op in &frame.ops {
            match op {
                CatDrawOp::RoundedRect {
                    x,
                    y,
                    w,
                    h,
                    rx,
                    fill,
                    stroke,
                    stroke_width,
                    transform,
                } => {
                    let local_tx = transform.as_ref().map_or_else(Matrix3x2::identity, |t| {
                        mul_matrix(
                            matrix_scale(t.scale, t.scale, t.pivot_x, t.pivot_y),
                            matrix_rotate(t.rotate_deg, t.pivot_x, t.pivot_y),
                        )
                    });
                    unsafe {
                        self.d2d_ctx.SetTransform(&mul_matrix(local_tx, world_tx));
                    }
                    let rr = RectF {
                        x: *x,
                        y: *y,
                        w: *w,
                        h: *h,
                    };
                    if let Some(tone) = fill {
                        let _ = self.fill_rounded(rr, *rx, tone_color(*tone));
                    }
                    if let Some(tone) = stroke
                        && *stroke_width > 0.0
                    {
                        let _ = self.stroke_rounded(rr, *rx, tone_color(*tone), *stroke_width);
                    }
                },
                CatDrawOp::Path {
                    commands,
                    svg_path: _,
                    fill,
                    stroke,
                    stroke_width,
                    round_joins_and_caps,
                    transform,
                    ..
                } => {
                    let svg_cmds = cat_cmds_to_svg_commands(commands);
                    if let Ok(geom) = build_d2d_path(&self.d2d_factory, &svg_cmds, fill.is_some()) {
                        let local_tx = transform.as_ref().map_or_else(Matrix3x2::identity, |t| {
                            mul_matrix(
                                matrix_scale(t.scale, t.scale, t.pivot_x, t.pivot_y),
                                matrix_rotate(t.rotate_deg, t.pivot_x, t.pivot_y),
                            )
                        });
                        unsafe {
                            self.d2d_ctx.SetTransform(&mul_matrix(local_tx, world_tx));
                            if let Some(tone) = fill
                                && let Ok(brush) = self.brush(tone_color(*tone))
                            {
                                self.d2d_ctx.FillGeometry(&geom, &brush, None);
                            }
                            if let Some(tone) = stroke
                                && *stroke_width > 0.0
                                && let Ok(brush) = self.brush(tone_color(*tone))
                            {
                                let style = if *round_joins_and_caps {
                                    &self.stroke_round
                                } else {
                                    &self.stroke_flat
                                };
                                self.d2d_ctx.DrawGeometry(&geom, &brush, *stroke_width, style);
                            }
                        }
                    }
                },
            }
        }

        unsafe {
            self.d2d_ctx.SetTransform(&Matrix3x2::identity());
        }

        if let Some(line) = &app.last_pet_transform.line
            && app.last_pet_transform.active
        {
            self.draw_text(
                line,
                &self.fmt_small,
                RectF {
                    x: rect.x - 40.0,
                    y: rect.y + rect.h + 4.0,
                    w: rect.w + 80.0,
                    h: 18.0,
                },
                palette.text_secondary,
                true,
            );
        }
    }

    fn draw_bird_overlay(
        &mut self,
        app: &mut AppController,
        win_w: f32,
        win_h: f32,
        palette: &ThemePalette,
    ) {
        let _ = self.fill_rect(
            RectF {
                x: 0.0,
                y: 0.0,
                w: win_w,
                h: win_h,
            },
            RgbaColor::rgba(0, 0, 0, 140),
        );
        let card = RectF {
            x: (win_w - 460.0) / 2.0,
            y: (win_h - 320.0) / 2.0,
            w: 460.0,
            h: 320.0,
        };
        let _ = self.fill_rounded(card, 16.0, palette.surface_elevated);
        self.draw_text(
            &format!("Uzu Bird   •   Score {}   Best {}", app.bird_game.score, app.bird_game.best_score),
            &self.fmt_title,
            RectF {
                x: card.x + 16.0,
                y: card.y + 12.0,
                w: card.w - 60.0,
                h: 24.0,
            },
            palette.text_primary,
            false,
        );
        self.draw_icon_button(
            app,
            RectF {
                x: card.x + card.w - 38.0,
                y: card.y + 10.0,
                w: 26.0,
                h: 26.0,
            },
            IconId::Close,
            UiAction::ToggleBirdGame,
            palette,
        );

        let arena = RectF {
            x: card.x + 16.0,
            y: card.y + 46.0,
            w: card.w - 32.0,
            h: 214.0,
        };
        app.bird_arena_rect = Some(arena);
        let _ = self.fill_rounded(arena, 12.0, palette.surface_secondary);

        let pipe_w = arena.w * 0.08;
        let gap_half = arena.h * 0.22;
        for pipe in &app.bird_game.pipes {
            let px = arena.x + pipe.x * arena.w - pipe_w / 2.0;
            let gy = arena.y + pipe.gap_y * arena.h;
            let _ = self.fill_rect(
                RectF {
                    x: px,
                    y: arena.y,
                    w: pipe_w,
                    h: (gy - gap_half - arena.y).max(0.0),
                },
                palette.text_muted,
            );
            let bottom_y = (gy + gap_half).min(arena.y + arena.h);
            let _ = self.fill_rect(
                RectF {
                    x: px,
                    y: bottom_y,
                    w: pipe_w,
                    h: (arena.y + arena.h - bottom_y).max(0.0),
                },
                palette.text_muted,
            );
        }

        let cat_dot = RectF {
            x: arena.x + arena.w * 0.24 - 16.0,
            y: arena.y + app.bird_game.cat_y * arena.h - 16.0,
            w: 32.0,
            h: 32.0,
        };
        let _ = self.fill_rounded(cat_dot, 16.0, palette.primary);

        let btn = RectF {
            x: card.x + 16.0,
            y: card.y + 272.0,
            w: 140.0,
            h: 32.0,
        };
        let _ = self.fill_rounded(btn, 8.0, palette.primary);
        let lbl = if app.bird_game.phase == BirdGamePhase::GameOver {
            "Play Again"
        } else {
            "Flap (Space)"
        };
        self.draw_text(
            lbl,
            &self.fmt_small,
            RectF {
                x: btn.x,
                y: btn.y + 8.0,
                w: btn.w,
                h: 16.0,
            },
            palette.primary_contrast,
            true,
        );
        app.hit_boxes.push(HitBox {
            x: btn.x,
            y: btn.y,
            w: btn.w,
            h: btn.h,
            action: UiAction::BirdFlapOrReset,
        });
    }

    fn draw_markdown_blocks(
        &mut self,
        app: &mut AppController,
        blocks: &[MarkdownBlock],
        x: f32,
        mut y: f32,
        w: f32,
        palette: &ThemePalette,
    ) -> f32 {
        for block in blocks {
            match block {
                MarkdownBlock::Heading {
                    level,
                    spans,
                } => {
                    let txt = flatten_spans(spans);
                    let fmt = if *level <= 1 {
                        &self.fmt_title
                    } else {
                        &self.fmt_body_bold
                    };
                    let h = self.measure_text_height(&txt, fmt, w).max(20.0);
                    self.draw_text(
                        &txt,
                        fmt,
                        RectF {
                            x,
                            y,
                            w,
                            h,
                        },
                        palette.text_primary,
                        false,
                    );
                    y += h + 8.0;
                },
                MarkdownBlock::CodeBlock {
                    language,
                    code,
                    ..
                } => {
                    let h = self.measure_text_height(code, &self.fmt_mono, w - 24.0).max(22.0);
                    let card = RectF {
                        x,
                        y,
                        w,
                        h: h + 38.0,
                    };
                    let _ = self.fill_rounded(card, 10.0, palette.surface_soft);
                    let lang = language.as_deref().unwrap_or("code");
                    self.draw_text(
                        lang,
                        &self.fmt_small,
                        RectF {
                            x: x + 12.0,
                            y: y + 8.0,
                            w: 160.0,
                            h: 16.0,
                        },
                        palette.text_muted,
                        false,
                    );
                    let cp_btn = RectF {
                        x: x + w - 58.0,
                        y: y + 6.0,
                        w: 48.0,
                        h: 20.0,
                    };
                    let _ = self.fill_rounded(cp_btn, 6.0, palette.control_fill);
                    self.draw_text(
                        "Copy",
                        &self.fmt_small,
                        RectF {
                            x: cp_btn.x,
                            y: cp_btn.y + 2.0,
                            w: cp_btn.w,
                            h: 16.0,
                        },
                        palette.text_primary,
                        true,
                    );
                    app.hit_boxes.push(HitBox {
                        x: cp_btn.x,
                        y: cp_btn.y,
                        w: cp_btn.w,
                        h: cp_btn.h,
                        action: UiAction::CopyCodeBlock(code.clone()),
                    });
                    self.draw_text(
                        code,
                        &self.fmt_mono,
                        RectF {
                            x: x + 12.0,
                            y: y + 30.0,
                            w: w - 24.0,
                            h,
                        },
                        palette.text_primary,
                        false,
                    );
                    y += card.h + 10.0;
                },
                MarkdownBlock::MathBlock {
                    expression,
                    ..
                } => {
                    let h = self.measure_text_height(&expression.readable_text, &self.fmt_mono, w - 24.0).max(20.0);
                    let card = RectF {
                        x,
                        y,
                        w,
                        h: h + 16.0,
                    };
                    let _ = self.fill_rounded(card, 8.0, palette.surface_soft);
                    self.draw_text(
                        &expression.readable_text,
                        &self.fmt_mono,
                        RectF {
                            x: x + 12.0,
                            y: y + 8.0,
                            w: w - 24.0,
                            h,
                        },
                        palette.text_primary,
                        false,
                    );
                    y += card.h + 8.0;
                },
                MarkdownBlock::List {
                    items,
                    ..
                } => {
                    for item in items {
                        let txt = format!("{} {}", item.marker, flatten_spans(&item.spans));
                        let h = self.measure_text_height(&txt, &self.fmt_body, w - 16.0).max(20.0);
                        self.draw_text(
                            &txt,
                            &self.fmt_body,
                            RectF {
                                x: x + 12.0,
                                y,
                                w: w - 16.0,
                                h,
                            },
                            palette.text_primary,
                            false,
                        );
                        y += h + 4.0;
                    }
                    y += 4.0;
                },
                MarkdownBlock::BlockQuote {
                    spans,
                } => {
                    let txt = flatten_spans(spans);
                    let h = self.measure_text_height(&txt, &self.fmt_body, w - 20.0).max(20.0);
                    let _ = self.fill_rect(
                        RectF {
                            x,
                            y,
                            w: 3.0,
                            h,
                        },
                        palette.border_strong,
                    );
                    self.draw_text(
                        &txt,
                        &self.fmt_body,
                        RectF {
                            x: x + 12.0,
                            y,
                            w: w - 20.0,
                            h,
                        },
                        palette.text_secondary,
                        false,
                    );
                    y += h + 8.0;
                },
                MarkdownBlock::Paragraph {
                    spans,
                } => {
                    let txt = flatten_spans(spans);
                    if !txt.is_empty() {
                        let h = self.measure_text_height(&txt, &self.fmt_body, w).max(20.0);
                        self.draw_text(
                            &txt,
                            &self.fmt_body,
                            RectF {
                                x,
                                y,
                                w,
                                h,
                            },
                            palette.text_primary,
                            false,
                        );
                        y += h + 8.0;
                    }
                },
                MarkdownBlock::Table {
                    headers,
                    rows,
                } => {
                    let col_count = headers.len().max(1);
                    let cw = w / (col_count as f32);
                    for (c, hdr) in headers.iter().enumerate() {
                        self.draw_text(
                            &flatten_spans(hdr),
                            &self.fmt_body_bold,
                            RectF {
                                x: x + (c as f32) * cw,
                                y,
                                w: cw,
                                h: 20.0,
                            },
                            palette.text_primary,
                            false,
                        );
                    }
                    y += 22.0;
                    for row in rows {
                        for (c, cell) in row.iter().enumerate() {
                            self.draw_text(
                                &flatten_spans(cell),
                                &self.fmt_small,
                                RectF {
                                    x: x + (c as f32) * cw,
                                    y,
                                    w: cw,
                                    h: 18.0,
                                },
                                palette.text_secondary,
                                false,
                            );
                        }
                        y += 20.0;
                    }
                    y += 6.0;
                },
                MarkdownBlock::ThematicBreak => {
                    let _ = self.draw_line([x, y + 6.0], [x + w, y + 6.0], palette.border_default, 1.0);
                    y += 14.0;
                },
            }
        }
        y
    }

    fn draw_chart(
        &self,
        spec: &ChartSpec,
        rect: RectF,
        palette: &ThemePalette,
    ) {
        let _ = self.fill_rounded(rect, 12.0, palette.surface_elevated);
        let _ = self.stroke_rounded(rect, 12.0, palette.border_default, 1.0);
        self.draw_text(
            &spec.title,
            &self.fmt_small,
            RectF {
                x: rect.x + 12.0,
                y: rect.y + 10.0,
                w: rect.w - 24.0,
                h: 18.0,
            },
            palette.text_primary,
            false,
        );

        let geom = normalize_chart_geometry(spec);
        let plot = RectF {
            x: rect.x + 18.0,
            y: rect.y + 36.0,
            w: rect.w - 36.0,
            h: rect.h - 52.0,
        };
        if matches!(geom.kind, ChartType::Pie | ChartType::Doughnut | ChartType::PolarArea) {
            let n = geom.slices.len().max(1);
            let bar_w = (plot.w / (n as f32)) * 0.6;
            for (i, slice) in geom.slices.iter().enumerate() {
                let bx = plot.x + (i as f32) * (plot.w / (n as f32)) + 6.0;
                let h = plot.h * slice.fraction.clamp(0.05, 1.0);
                let col = palette.chart_series[slice.color_index % palette.chart_series.len()];
                let _ = self.fill_rounded(
                    RectF {
                        x: bx,
                        y: plot.y + plot.h - h,
                        w: bar_w,
                        h,
                    },
                    4.0,
                    col,
                );
            }
        } else if let Some(series) = geom.series.first()
            && !series.points.is_empty()
        {
            let col = palette.chart_series[series.color_index % palette.chart_series.len()];
            if geom.kind == ChartType::Line {
                for pair in series.points.windows(2) {
                    let p0 = [plot.x + pair[0].x * plot.w, plot.y + plot.h * (1.0 - pair[0].y)];
                    let p1 = [plot.x + pair[1].x * plot.w, plot.y + plot.h * (1.0 - pair[1].y)];
                    let _ = self.draw_line(p0, p1, col, 2.5);
                }
            } else {
                let n = series.points.len().max(1);
                let bw = (plot.w / (n as f32)) * 0.55;
                for (i, pt) in series.points.iter().enumerate() {
                    let bx = plot.x + (i as f32) * (plot.w / (n as f32)) + (plot.w / (n as f32) - bw) / 2.0;
                    let bh = (plot.h * pt.y.clamp(0.0, 1.0)).max(2.0);
                    let _ = self.fill_rounded(
                        RectF {
                            x: bx,
                            y: plot.y + plot.h - bh,
                            w: bw,
                            h: bh,
                        },
                        4.0,
                        col,
                    );
                }
            }
        }
    }

    fn draw_icon_button(
        &mut self,
        app: &mut AppController,
        rect: RectF,
        icon: IconId,
        action: UiAction,
        palette: &ThemePalette,
    ) {
        let hovered = app.pointer_pos[0] >= rect.x
            && app.pointer_pos[0] <= rect.x + rect.w
            && app.pointer_pos[1] >= rect.y
            && app.pointer_pos[1] <= rect.y + rect.h;
        if hovered {
            let _ = self.fill_rounded(rect, 6.0, palette.control_fill_hover);
        }
        let icon_rect = RectF {
            x: rect.x + 5.0,
            y: rect.y + 5.0,
            w: rect.w - 10.0,
            h: rect.h - 10.0,
        };
        let _ = self.draw_icon(icon, icon_rect, palette.text_primary);
        app.hit_boxes.push(HitBox {
            x: rect.x,
            y: rect.y,
            w: rect.w,
            h: rect.h,
            action,
        });
    }

    fn draw_icon(
        &mut self,
        icon: IconId,
        rect: RectF,
        color: RgbaColor,
    ) -> WindowsAppResult<()> {
        let spec = icon_spec(icon);
        let brush = self.brush(color)?;
        let scale = rect.w.min(rect.h) / spec.view_box_size.max(1.0);
        let tx = Matrix3x2 {
            M11: scale,
            M12: 0.0,
            M21: 0.0,
            M22: scale,
            M31: rect.x,
            M32: rect.y,
        };
        unsafe {
            self.d2d_ctx.SetTransform(&tx);
        }
        for (idx, path_spec) in spec.paths.iter().enumerate() {
            if !self.icon_paths.contains_key(&(icon, idx)) {
                let parsed = parse_svg_path(path_spec.d);
                let geom = build_d2d_path(&self.d2d_factory, &parsed.commands, path_spec.filled)?;
                self.icon_paths.insert((icon, idx), (parsed, geom));
            }
            if let Some((_, geom)) = self.icon_paths.get(&(icon, idx)) {
                unsafe {
                    if path_spec.filled {
                        self.d2d_ctx.FillGeometry(geom, &brush, None);
                    }
                    if path_spec.stroked && path_spec.stroke_width > 0.0 {
                        self.d2d_ctx.DrawGeometry(geom, &brush, path_spec.stroke_width, &self.stroke_round);
                    }
                }
            }
        }
        unsafe {
            self.d2d_ctx.SetTransform(&Matrix3x2::identity());
        }
        Ok(())
    }

    fn brush(
        &self,
        color: RgbaColor,
    ) -> WindowsAppResult<ID2D1SolidColorBrush> {
        unsafe { Ok(self.d2d_ctx.CreateSolidColorBrush(&to_d2d_color(color), None)?) }
    }

    fn fill_rect(
        &self,
        rect: RectF,
        color: RgbaColor,
    ) -> WindowsAppResult<()> {
        let brush = self.brush(color)?;
        let r = D2D_RECT_F {
            left: rect.x,
            top: rect.y,
            right: rect.x + rect.w,
            bottom: rect.y + rect.h,
        };
        unsafe {
            self.d2d_ctx.FillRectangle(&r, &brush);
        }
        Ok(())
    }

    fn fill_rounded(
        &self,
        rect: RectF,
        radius: f32,
        color: RgbaColor,
    ) -> WindowsAppResult<()> {
        let brush = self.brush(color)?;
        let rr = D2D1_ROUNDED_RECT {
            rect: D2D_RECT_F {
                left: rect.x,
                top: rect.y,
                right: rect.x + rect.w,
                bottom: rect.y + rect.h,
            },
            radiusX: radius,
            radiusY: radius,
        };
        unsafe {
            self.d2d_ctx.FillRoundedRectangle(&rr, &brush);
        }
        Ok(())
    }

    fn stroke_rounded(
        &self,
        rect: RectF,
        radius: f32,
        color: RgbaColor,
        stroke_w: f32,
    ) -> WindowsAppResult<()> {
        let brush = self.brush(color)?;
        let rr = D2D1_ROUNDED_RECT {
            rect: D2D_RECT_F {
                left: rect.x,
                top: rect.y,
                right: rect.x + rect.w,
                bottom: rect.y + rect.h,
            },
            radiusX: radius,
            radiusY: radius,
        };
        unsafe {
            self.d2d_ctx.DrawRoundedRectangle(&rr, &brush, stroke_w, &self.stroke_round);
        }
        Ok(())
    }

    fn draw_line(
        &self,
        p0: [f32; 2],
        p1: [f32; 2],
        color: RgbaColor,
        stroke_w: f32,
    ) -> WindowsAppResult<()> {
        let brush = self.brush(color)?;
        unsafe {
            self.d2d_ctx.DrawLine(
                Vector2 {
                    X: p0[0],
                    Y: p0[1],
                },
                Vector2 {
                    X: p1[0],
                    Y: p1[1],
                },
                &brush,
                stroke_w,
                &self.stroke_round,
            );
        }
        Ok(())
    }

    fn draw_text(
        &self,
        text: &str,
        fmt: &IDWriteTextFormat,
        rect: RectF,
        color: RgbaColor,
        center: bool,
    ) {
        let wide: Vec<u16> = text.encode_utf16().collect();
        unsafe {
            let Ok(layout) = self.dwrite.CreateTextLayout(&wide, fmt, rect.w.max(1.0), rect.h.max(1.0)) else {
                return;
            };
            let _ = layout.SetTextAlignment(if center {
                DWRITE_TEXT_ALIGNMENT_CENTER
            } else {
                DWRITE_TEXT_ALIGNMENT_LEADING
            });
            if let Ok(brush) = self.brush(color) {
                self.d2d_ctx.DrawTextLayout(
                    Vector2 {
                        X: rect.x,
                        Y: rect.y,
                    },
                    &layout,
                    &brush,
                    D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT,
                );
            }
        }
    }

    fn measure_text_height(
        &self,
        text: &str,
        fmt: &IDWriteTextFormat,
        max_w: f32,
    ) -> f32 {
        let wide: Vec<u16> = text.encode_utf16().collect();
        unsafe {
            let Ok(layout) = self.dwrite.CreateTextLayout(&wide, fmt, max_w.max(10.0), 10000.0) else {
                return 20.0;
            };
            let mut metrics = DWRITE_TEXT_METRICS::default();
            if layout.GetMetrics(&mut metrics).is_ok() {
                metrics.height.max(18.0)
            } else {
                20.0
            }
        }
    }

    fn measure_text_width(
        &self,
        text: &str,
        fmt: &IDWriteTextFormat,
    ) -> f32 {
        let wide: Vec<u16> = text.encode_utf16().collect();
        unsafe {
            let Ok(layout) = self.dwrite.CreateTextLayout(&wide, fmt, 2000.0, 2000.0) else {
                return 100.0;
            };
            let mut metrics = DWRITE_TEXT_METRICS::default();
            if layout.GetMetrics(&mut metrics).is_ok() {
                metrics.widthIncludingTrailingWhitespace.max(20.0)
            } else {
                100.0
            }
        }
    }
}

fn flatten_spans(spans: &[InlineSpan]) -> String {
    let mut out = String::new();
    for span in spans {
        match span {
            InlineSpan::Text {
                value,
            }
            | InlineSpan::Code {
                value,
            } => out.push_str(value),
            InlineSpan::Strong {
                spans,
            }
            | InlineSpan::Emphasis {
                spans,
            }
            | InlineSpan::Strikethrough {
                spans,
            } => {
                out.push_str(&flatten_spans(spans));
            },
            InlineSpan::Link {
                label,
                ..
            } => out.push_str(label),
            InlineSpan::Math {
                expression,
            } => out.push_str(&expression.readable_text),
        }
    }
    out
}

fn to_d2d_color(color: RgbaColor) -> D2D1_COLOR_F {
    let rgba = color.as_f32_rgba();
    D2D1_COLOR_F {
        r: rgba[0],
        g: rgba[1],
        b: rgba[2],
        a: rgba[3],
    }
}

fn matrix_translate(
    tx: f32,
    ty: f32,
) -> Matrix3x2 {
    Matrix3x2 {
        M11: 1.0,
        M12: 0.0,
        M21: 0.0,
        M22: 1.0,
        M31: tx,
        M32: ty,
    }
}

fn matrix_scale(
    sx: f32,
    sy: f32,
    cx: f32,
    cy: f32,
) -> Matrix3x2 {
    Matrix3x2 {
        M11: sx,
        M12: 0.0,
        M21: 0.0,
        M22: sy,
        M31: cx - cx * sx,
        M32: cy - cy * sy,
    }
}

fn matrix_rotate(
    deg: f32,
    cx: f32,
    cy: f32,
) -> Matrix3x2 {
    let rad = deg.to_radians();
    let (s, c) = rad.sin_cos();
    Matrix3x2 {
        M11: c,
        M12: s,
        M21: -s,
        M22: c,
        M31: cx - c * cx + s * cy,
        M32: cy - s * cx - c * cy,
    }
}

fn mul_matrix(
    a: Matrix3x2,
    b: Matrix3x2,
) -> Matrix3x2 {
    Matrix3x2 {
        M11: a.M11 * b.M11 + a.M12 * b.M21,
        M12: a.M11 * b.M12 + a.M12 * b.M22,
        M21: a.M21 * b.M11 + a.M22 * b.M21,
        M22: a.M21 * b.M12 + a.M22 * b.M22,
        M31: a.M31 * b.M11 + a.M32 * b.M21 + b.M31,
        M32: a.M31 * b.M12 + a.M32 * b.M22 + b.M32,
    }
}
