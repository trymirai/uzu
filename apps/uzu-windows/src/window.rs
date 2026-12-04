use std::{cell::RefCell, path::PathBuf, ptr::null_mut};

use uzu_app_core::{WINDOW_MIN_HEIGHT_PX, WINDOW_MIN_WIDTH_PX, ZoomStep};
use windows::Win32::{
    Foundation::{HANDLE, HGLOBAL, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM},
    Graphics::{
        Dwm::{
            DWMSBT_MAINWINDOW, DWMWA_SYSTEMBACKDROP_TYPE, DWMWA_USE_IMMERSIVE_DARK_MODE,
            DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND, DwmExtendFrameIntoClientArea, DwmSetWindowAttribute,
        },
        Gdi::{GetStockObject, HBRUSH, InvalidateRect, ScreenToClient, UpdateWindow, WHITE_BRUSH},
    },
    System::{
        Com::{
            CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
            CoUninitialize,
        },
        DataExchange::{CloseClipboard, EmptyClipboard, GetClipboardData, OpenClipboard, SetClipboardData},
        LibraryLoader::GetModuleHandleW,
        Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock},
        Ole::CF_UNICODETEXT,
    },
    UI::{
        Controls::MARGINS,
        HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForWindow, SetProcessDpiAwarenessContext},
        Input::{
            Ime::{GCS_RESULTSTR, ImmGetCompositionStringW, ImmGetContext, ImmReleaseContext},
            KeyboardAndMouse::{GetKeyState, VK_BACK, VK_CONTROL, VK_RETURN, VK_SHIFT, VK_SPACE},
        },
        Shell::{
            FOS_ALLOWMULTISELECT, FOS_OVERWRITEPROMPT, FileOpenDialog, FileSaveDialog, IFileOpenDialog,
            IFileSaveDialog, SIGDN_FILESYSPATH,
        },
        WindowsAndMessaging::{
            CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DispatchMessageW, GetClientRect, GetMessageW,
            HTBOTTOM, HTBOTTOMLEFT, HTBOTTOMRIGHT, HTCAPTION, HTCLIENT, HTLEFT, HTMAXBUTTON, HTRIGHT, HTTOP, HTTOPLEFT,
            HTTOPRIGHT, IDC_ARROW, IsZoomed, KillTimer, LoadCursorW, LoadIconW, MINMAXINFO, MSG, NCCALCSIZE_PARAMS,
            PostQuitMessage, RegisterClassExW, SW_MAXIMIZE, SW_MINIMIZE, SW_RESTORE, SW_SHOW, SWP_FRAMECHANGED,
            SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SetTimer, SetWindowPos, ShowWindow, TranslateMessage,
            USER_DEFAULT_SCREEN_DPI, WM_CHAR, WM_CLOSE, WM_CREATE, WM_DESTROY, WM_DPICHANGED, WM_ERASEBKGND,
            WM_GETMINMAXINFO, WM_GETOBJECT, WM_IME_COMPOSITION, WM_KEYDOWN, WM_LBUTTONDOWN, WM_MOUSEMOVE,
            WM_MOUSEWHEEL, WM_NCCALCSIZE, WM_NCHITTEST, WM_PAINT, WM_SETTINGCHANGE, WM_SIZE, WM_TIMER, WNDCLASSEXW,
            WS_CAPTION, WS_MAXIMIZEBOX, WS_MINIMIZEBOX, WS_OVERLAPPEDWINDOW, WS_SYSMENU, WS_THICKFRAME,
        },
    },
};
use windows_core::{BOOL, PCWSTR, w};

use crate::{
    app::{AppController, DeferredHostCommand, UiAction, WM_APP_WAKEUP},
    d2d_renderer::D2dRenderer,
    error::WindowsAppResult,
    uia,
};

struct WindowBundle {
    controller: AppController,
    renderer: Option<D2dRenderer>,
}

thread_local! {
    static WINDOW_STATE: RefCell<Option<WindowBundle>> = const { RefCell::new(None) };
}

pub fn run() -> WindowsAppResult<()> {
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()?;
    }

    let result = run_message_loop();
    unsafe {
        CoUninitialize();
    }
    result
}

fn run_message_loop() -> WindowsAppResult<()> {
    unsafe {
        let hinstance = GetModuleHandleW(None)?;
        let class_name = w!("UzuWindowsMainWindowClass");
        let app_icon = LoadIconW(Some(hinstance.into()), PCWSTR(std::ptr::without_provenance(1))).unwrap_or_default();
        let wc = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wnd_proc),
            hInstance: hinstance.into(),
            hIcon: app_icon,
            hIconSm: app_icon,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            hbrBackground: HBRUSH(GetStockObject(WHITE_BRUSH).0),
            lpszClassName: class_name,
            ..Default::default()
        };
        RegisterClassExW(&wc);

        let hwnd = CreateWindowExW(
            Default::default(),
            class_name,
            w!("Uzu"),
            WS_OVERLAPPEDWINDOW | WS_CAPTION | WS_SYSMENU | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX,
            120,
            80,
            1200,
            800,
            None,
            None,
            Some(hinstance.into()),
            None,
        )?;

        apply_dwm_attributes(hwnd, is_windows_dark_theme());
        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = UpdateWindow(hwnd);
        let _ = SetWindowPos(hwnd, None, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED);

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    Ok(())
}

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_CREATE => {
            unsafe {
                let mut client = RECT::default();
                let _ = GetClientRect(hwnd, &mut client);
                let dpi = GetDpiForWindow(hwnd).max(USER_DEFAULT_SCREEN_DPI) as f32;
                let w = (client.right - client.left).max(1) as u32;
                let h = (client.bottom - client.top).max(1) as u32;
                let system_dark = is_windows_dark_theme();
                if let Ok(controller) = AppController::new(hwnd, system_dark) {
                    let renderer = D2dRenderer::new(hwnd, w, h, dpi).ok();
                    WINDOW_STATE.with(|slot| {
                        *slot.borrow_mut() = Some(WindowBundle {
                            controller,
                            renderer,
                        });
                    });
                }
                let _ = SetTimer(Some(hwnd), 1, 16, None);
            }
            LRESULT(0)
        },
        WM_SIZE => {
            let width = (lparam.0 & 0xffff) as u32;
            let height = ((lparam.0 >> 16) & 0xffff) as u32;
            unsafe {
                let dpi = GetDpiForWindow(hwnd).max(USER_DEFAULT_SCREEN_DPI) as f32;
                WINDOW_STATE.with(|slot| {
                    if let Some(bundle) = slot.borrow_mut().as_mut()
                        && let Some(r) = &mut bundle.renderer
                    {
                        let _ = r.resize(width, height, dpi);
                    }
                });
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
            LRESULT(0)
        },
        WM_DPICHANGED => {
            let new_dpi = (wparam.0 & 0xffff) as f32;
            unsafe {
                let suggested = &*(lparam.0 as *const RECT);
                let _ = SetWindowPos(
                    hwnd,
                    None,
                    suggested.left,
                    suggested.top,
                    suggested.right - suggested.left,
                    suggested.bottom - suggested.top,
                    SWP_NOZORDER,
                );
                WINDOW_STATE.with(|slot| {
                    if let Some(bundle) = slot.borrow_mut().as_mut()
                        && let Some(r) = &mut bundle.renderer
                    {
                        let _ = r.resize(
                            (suggested.right - suggested.left).max(1) as u32,
                            (suggested.bottom - suggested.top).max(1) as u32,
                            new_dpi,
                        );
                    }
                });
            }
            LRESULT(0)
        },
        WM_NCCALCSIZE => {
            if wparam.0 != 0 {
                let params = unsafe { &mut *(lparam.0 as *mut NCCALCSIZE_PARAMS) };
                params.rgrc[0].top += 1;
                return LRESULT(0);
            }
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        },
        WM_NCHITTEST => unsafe {
            let mut pt = POINT {
                x: (lparam.0 as i16) as i32,
                y: ((lparam.0 >> 16) as i16) as i32,
            };
            let mut win_rect = RECT::default();
            let _ = windows::Win32::UI::WindowsAndMessaging::GetWindowRect(hwnd, &mut win_rect);
            let border = 6;
            let left = pt.x < win_rect.left + border;
            let right = pt.x >= win_rect.right - border;
            let top = pt.y < win_rect.top + border;
            let bottom = pt.y >= win_rect.bottom - border;
            if !IsZoomed(hwnd).as_bool() {
                if top && left {
                    return LRESULT(HTTOPLEFT as isize);
                }
                if top && right {
                    return LRESULT(HTTOPRIGHT as isize);
                }
                if bottom && left {
                    return LRESULT(HTBOTTOMLEFT as isize);
                }
                if bottom && right {
                    return LRESULT(HTBOTTOMRIGHT as isize);
                }
                if left {
                    return LRESULT(HTLEFT as isize);
                }
                if right {
                    return LRESULT(HTRIGHT as isize);
                }
                if top {
                    return LRESULT(HTTOP as isize);
                }
                if bottom {
                    return LRESULT(HTBOTTOM as isize);
                }
            }

            let _ = ScreenToClient(hwnd, &mut pt);
            let dpi = GetDpiForWindow(hwnd).max(USER_DEFAULT_SCREEN_DPI) as f32;
            let scale = dpi / 96.0;
            let lx = (pt.x as f32) / scale;
            let ly = (pt.y as f32) / scale;

            let hit_code = WINDOW_STATE.with(|slot| {
                let guard = slot.borrow();
                let Some(bundle) = guard.as_ref() else {
                    return HTCLIENT;
                };
                if let Some(max_rect) = bundle.controller.maximize_button_rect
                    && max_rect.contains(lx, ly)
                {
                    return HTMAXBUTTON;
                }
                if bundle.controller.caption_rects.iter().any(|r| r.contains(lx, ly))
                    && !bundle.controller.hit_boxes.iter().any(|h| h.contains(lx, ly))
                {
                    return HTCAPTION;
                }
                HTCLIENT
            });
            LRESULT(hit_code as isize)
        },
        WM_GETMINMAXINFO => {
            unsafe {
                let info = &mut *(lparam.0 as *mut MINMAXINFO);
                let dpi = GetDpiForWindow(hwnd).max(USER_DEFAULT_SCREEN_DPI) as f32;
                let scale = dpi / 96.0;
                info.ptMinTrackSize.x = ((WINDOW_MIN_WIDTH_PX as f32) * scale) as i32;
                info.ptMinTrackSize.y = ((WINDOW_MIN_HEIGHT_PX as f32) * scale) as i32;
            }
            LRESULT(0)
        },
        WM_GETOBJECT => uia::handle_wm_getobject(hwnd, wparam, lparam, "Uzu"),
        WM_ERASEBKGND => LRESULT(1),
        WM_TIMER => {
            WINDOW_STATE.with(|slot| {
                if let Some(bundle) = slot.borrow_mut().as_mut() {
                    bundle.controller.sync_from_model();
                    bundle.controller.step_animations();
                }
            });
            unsafe {
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
            LRESULT(0)
        },
        WM_APP_WAKEUP => {
            WINDOW_STATE.with(|slot| {
                if let Some(bundle) = slot.borrow_mut().as_mut() {
                    bundle.controller.sync_from_model();
                }
            });
            unsafe {
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
            LRESULT(0)
        },
        WM_PAINT => {
            WINDOW_STATE.with(|slot| {
                if let Some(bundle) = slot.borrow_mut().as_mut() {
                    if let Some(renderer) = &mut bundle.renderer {
                        let _ = renderer.render(&mut bundle.controller);
                    }
                    process_deferred_commands(hwnd, &mut bundle.controller);
                }
            });
            let _ = unsafe { windows::Win32::Graphics::Gdi::ValidateRect(Some(hwnd), None) };
            LRESULT(0)
        },
        WM_MOUSEMOVE => {
            let (lx, ly) = pointer_dip(hwnd, lparam);
            WINDOW_STATE.with(|slot| {
                if let Some(bundle) = slot.borrow_mut().as_mut() {
                    bundle.controller.handle_mouse_move(lx, ly);
                }
            });
            unsafe {
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
            LRESULT(0)
        },
        WM_LBUTTONDOWN => {
            let (lx, ly) = pointer_dip(hwnd, lparam);
            WINDOW_STATE.with(|slot| {
                if let Some(bundle) = slot.borrow_mut().as_mut() {
                    bundle.controller.handle_left_click(lx, ly);
                    process_deferred_commands(hwnd, &mut bundle.controller);
                }
            });
            unsafe {
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
            LRESULT(0)
        },
        WM_MOUSEWHEEL => {
            let delta = ((wparam.0 >> 16) as i16) as f32;
            let mut pt = POINT {
                x: (lparam.0 as i16) as i32,
                y: ((lparam.0 >> 16) as i16) as i32,
            };
            unsafe {
                let _ = ScreenToClient(hwnd, &mut pt);
                let dpi = GetDpiForWindow(hwnd).max(USER_DEFAULT_SCREEN_DPI) as f32;
                let scale = dpi / 96.0;
                WINDOW_STATE.with(|slot| {
                    if let Some(bundle) = slot.borrow_mut().as_mut() {
                        bundle.controller.handle_mouse_wheel((pt.x as f32) / scale, (pt.y as f32) / scale, delta);
                    }
                });
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
            LRESULT(0)
        },
        WM_CHAR => {
            if let Some(ch) = char::from_u32(wparam.0 as u32) {
                WINDOW_STATE.with(|slot| {
                    if let Some(bundle) = slot.borrow_mut().as_mut() {
                        bundle.controller.handle_char_input(ch);
                    }
                });
                unsafe {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            LRESULT(0)
        },
        WM_IME_COMPOSITION => {
            if (lparam.0 as u32) & GCS_RESULTSTR.0 != 0
                && let Some(text) = read_ime_result_string(hwnd)
            {
                WINDOW_STATE.with(|slot| {
                    if let Some(bundle) = slot.borrow_mut().as_mut() {
                        bundle.controller.handle_text_paste(&text);
                    }
                });
                unsafe {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
                return LRESULT(0);
            }
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        },
        WM_KEYDOWN => {
            let vk = wparam.0 as u16;
            let ctrl_down = unsafe { GetKeyState(VK_CONTROL.0 as i32) } < 0;
            let shift_down = unsafe { GetKeyState(VK_SHIFT.0 as i32) } < 0;
            WINDOW_STATE.with(|slot| {
                if let Some(bundle) = slot.borrow_mut().as_mut() {
                    if ctrl_down {
                        match vk {
                            0x56 => {
                                if let Some(text) = read_clipboard_text(hwnd) {
                                    bundle.controller.handle_text_paste(&text);
                                }
                            },
                            0x43 => {
                                let text = bundle.controller.active_text().to_string();
                                if !text.is_empty() {
                                    write_clipboard_text(hwnd, &text);
                                }
                            },
                            0xBB => bundle.controller.dispatch_action(UiAction::StepZoom(ZoomStep::In)),
                            0xBD => bundle.controller.dispatch_action(UiAction::StepZoom(ZoomStep::Out)),
                            0x30 => bundle.controller.dispatch_action(UiAction::StepZoom(ZoomStep::Reset)),
                            _ => {},
                        }
                    } else if vk == VK_BACK.0 {
                        bundle.controller.handle_backspace();
                    } else if vk == VK_SPACE.0 && bundle.controller.bird_game_active {
                        bundle.controller.dispatch_action(UiAction::BirdFlapOrReset);
                    } else if vk == VK_RETURN.0 {
                        if shift_down {
                            bundle.controller.handle_char_input('\n');
                        } else {
                            bundle.controller.dispatch_action(UiAction::SendOrStop);
                        }
                    }
                    process_deferred_commands(hwnd, &mut bundle.controller);
                }
            });
            unsafe {
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
            LRESULT(0)
        },
        WM_SETTINGCHANGE => {
            let dark = is_windows_dark_theme();
            WINDOW_STATE.with(|slot| {
                if let Some(bundle) = slot.borrow_mut().as_mut() {
                    bundle.controller.update_system_dark(dark);
                    process_deferred_commands(hwnd, &mut bundle.controller);
                }
            });
            unsafe {
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
            LRESULT(0)
        },
        WM_CLOSE | WM_DESTROY => {
            unsafe {
                let _ = KillTimer(Some(hwnd), 1);
                WINDOW_STATE.with(|slot| {
                    *slot.borrow_mut() = None;
                });
                PostQuitMessage(0);
            }
            LRESULT(0)
        },
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn process_deferred_commands(
    hwnd: HWND,
    controller: &mut AppController,
) {
    let cmds = std::mem::take(&mut controller.deferred_commands);
    for cmd in cmds {
        match cmd {
            DeferredHostCommand::PickAttachments => {
                if let Some(paths) = open_file_dialog(hwnd) {
                    controller.attach_files(&paths);
                }
            },
            DeferredHostCommand::ExportZip {
                suggested_name,
                bytes,
            } => {
                if let Some(path) = save_file_dialog(hwnd, &suggested_name) {
                    let _ = std::fs::write(path, bytes);
                }
            },
            DeferredHostCommand::ExportLogs {
                suggested_name,
                text,
            } => {
                if let Some(path) = save_file_dialog(hwnd, &suggested_name) {
                    let _ = std::fs::write(path, text);
                }
            },
            DeferredHostCommand::CopyToClipboard(text) => write_clipboard_text(hwnd, &text),
            DeferredHostCommand::Minimize => unsafe {
                let _ = ShowWindow(hwnd, SW_MINIMIZE);
            },
            DeferredHostCommand::ToggleMaximize => unsafe {
                let cmd = if IsZoomed(hwnd).as_bool() {
                    SW_RESTORE
                } else {
                    SW_MAXIMIZE
                };
                let _ = ShowWindow(hwnd, cmd);
            },
            DeferredHostCommand::Close => unsafe {
                PostQuitMessage(0);
            },
            DeferredHostCommand::ApplyWindowTheme(is_dark) => apply_dwm_attributes(hwnd, is_dark),
        }
    }
}

fn pointer_dip(
    hwnd: HWND,
    lparam: LPARAM,
) -> (f32, f32) {
    let px = (lparam.0 as i16) as f32;
    let py = ((lparam.0 >> 16) as i16) as f32;
    let dpi = unsafe { GetDpiForWindow(hwnd).max(USER_DEFAULT_SCREEN_DPI) as f32 };
    let scale = dpi / 96.0;
    (px / scale, py / scale)
}

fn apply_dwm_attributes(
    hwnd: HWND,
    is_dark: bool,
) {
    unsafe {
        let backdrop = DWMSBT_MAINWINDOW;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_SYSTEMBACKDROP_TYPE,
            &backdrop as *const _ as *const _,
            size_of_val(&backdrop) as u32,
        );
        let dark: BOOL = BOOL(i32::from(is_dark));
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            &dark as *const _ as *const _,
            size_of_val(&dark) as u32,
        );
        let corner = DWMWCP_ROUND;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            &corner as *const _ as *const _,
            size_of_val(&corner) as u32,
        );
        let margins = MARGINS {
            cxLeftWidth: -1,
            cxRightWidth: -1,
            cyTopHeight: -1,
            cyBottomHeight: -1,
        };
        let _ = DwmExtendFrameIntoClientArea(hwnd, &margins);
    }
}

fn is_windows_dark_theme() -> bool {
    false
}

fn read_ime_result_string(hwnd: HWND) -> Option<String> {
    unsafe {
        let himc = ImmGetContext(hwnd);
        if himc.0.is_null() {
            return None;
        }
        let bytes = ImmGetCompositionStringW(himc, GCS_RESULTSTR, None, 0);
        if bytes <= 0 {
            let _ = ImmReleaseContext(hwnd, himc);
            return None;
        }
        let u16_len = (bytes as usize) / 2;
        let mut buf = vec![0u16; u16_len];
        let _ = ImmGetCompositionStringW(himc, GCS_RESULTSTR, Some(buf.as_mut_ptr() as *mut _), bytes as u32);
        let _ = ImmReleaseContext(hwnd, himc);
        Some(String::from_utf16_lossy(&buf))
    }
}

fn open_file_dialog(hwnd: HWND) -> Option<Vec<PathBuf>> {
    unsafe {
        let dialog: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER).ok()?;
        let _ = dialog.SetOptions(FOS_ALLOWMULTISELECT);
        if dialog.Show(Some(hwnd)).is_err() {
            return None;
        }
        let results = dialog.GetResults().ok()?;
        let count = results.GetCount().ok()?;
        let mut paths = Vec::new();
        for idx in 0..count {
            if let Ok(item) = results.GetItemAt(idx)
                && let Ok(raw) = item.GetDisplayName(SIGDN_FILESYSPATH)
            {
                let s = raw.to_string().unwrap_or_default();
                CoTaskMemFree(Some(raw.0 as *const _));
                if !s.is_empty() {
                    paths.push(PathBuf::from(s));
                }
            }
        }
        Some(paths)
    }
}

fn save_file_dialog(
    hwnd: HWND,
    suggested_name: &str,
) -> Option<PathBuf> {
    unsafe {
        let dialog: IFileSaveDialog = CoCreateInstance(&FileSaveDialog, None, CLSCTX_INPROC_SERVER).ok()?;
        let _ = dialog.SetOptions(FOS_OVERWRITEPROMPT);
        let wide_name: Vec<u16> = suggested_name.encode_utf16().chain(std::iter::once(0)).collect();
        let _ = dialog.SetFileName(PCWSTR(wide_name.as_ptr()));
        if dialog.Show(Some(hwnd)).is_err() {
            return None;
        }
        let item = dialog.GetResult().ok()?;
        let raw = item.GetDisplayName(SIGDN_FILESYSPATH).ok()?;
        let path_str = raw.to_string().unwrap_or_default();
        CoTaskMemFree(Some(raw.0 as *const _));
        (!path_str.is_empty()).then(|| PathBuf::from(path_str))
    }
}

fn read_clipboard_text(hwnd: HWND) -> Option<String> {
    unsafe {
        if OpenClipboard(Some(hwnd)).is_err() {
            return None;
        }
        let mut out = None;
        if let Ok(handle) = GetClipboardData(CF_UNICODETEXT.0 as u32) {
            let hglobal = HGLOBAL(handle.0);
            let ptr = GlobalLock(hglobal) as *const u16;
            if !ptr.is_null() {
                let mut len = 0usize;
                while *ptr.add(len) != 0 {
                    len += 1;
                }
                let slice = std::slice::from_raw_parts(ptr, len);
                out = Some(String::from_utf16_lossy(slice));
                let _ = GlobalUnlock(hglobal);
            }
        }
        let _ = CloseClipboard();
        out
    }
}

fn write_clipboard_text(
    hwnd: HWND,
    text: &str,
) {
    let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let byte_len = wide.len() * size_of::<u16>();
    unsafe {
        if OpenClipboard(Some(hwnd)).is_err() {
            return;
        }
        let _ = EmptyClipboard();
        if let Ok(hmem) = GlobalAlloc(GMEM_MOVEABLE, byte_len) {
            let ptr = GlobalLock(hmem) as *mut u16;
            if !ptr.is_null() {
                std::ptr::copy_nonoverlapping(wide.as_ptr(), ptr, wide.len());
                let _ = GlobalUnlock(hmem);
                let _ = SetClipboardData(CF_UNICODETEXT.0 as u32, Some(HANDLE(hmem.0)));
            }
        }
        let _ = CloseClipboard();
        let _ = null_mut::<u8>();
    }
}
