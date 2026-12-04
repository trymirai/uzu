use tauri::{
    AppHandle, Emitter, Manager,
    menu::{AboutMetadata, MenuBuilder, MenuItem, SubmenuBuilder, WINDOW_SUBMENU_ID},
};

use crate::error::{AppError, AppResult};

const MENU_NEW_CHAT_ID: &str = "menu:new-chat";
const MENU_SETTINGS_ID: &str = "menu:settings";
const MENU_ZOOM_IN_ID: &str = "menu:zoom-in";
const MENU_ZOOM_OUT_ID: &str = "menu:zoom-out";
const MENU_ZOOM_RESET_ID: &str = "menu:zoom-reset";

pub fn show_and_focus_main(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

pub fn setup_app_menu(app: &AppHandle) -> tauri::Result<()> {
    let package = app.package_info();
    let bundle = &app.config().bundle;
    let about = AboutMetadata {
        name: Some(package.name.clone()),
        version: Some(package.version.to_string()),
        copyright: bundle.copyright.clone(),
        authors: bundle.publisher.clone().map(|publisher| vec![publisher]),
        ..Default::default()
    };
    let settings = MenuItem::with_id(app, MENU_SETTINGS_ID, "Settings…", true, Some("CmdOrCtrl+,"))?;
    let file_menu = SubmenuBuilder::new(app, "File")
        .item(&MenuItem::with_id(app, MENU_NEW_CHAT_ID, "New Chat", true, Some("CmdOrCtrl+N"))?)
        .separator();
    #[cfg(target_os = "macos")]
    let file_menu = file_menu.close_window();
    #[cfg(not(target_os = "macos"))]
    let file_menu = file_menu.item(&settings).separator().quit();
    let file_menu = file_menu.build()?;
    let edit_menu =
        SubmenuBuilder::new(app, "Edit").undo().redo().separator().cut().copy().paste().select_all().build()?;
    let view_menu = SubmenuBuilder::new(app, "View")
        .item(&MenuItem::with_id(app, MENU_ZOOM_RESET_ID, "Actual Size", true, Some("CmdOrCtrl+0"))?)
        .item(&MenuItem::with_id(app, MENU_ZOOM_IN_ID, "Zoom In", true, Some("CmdOrCtrl+="))?)
        .item(&MenuItem::with_id(app, MENU_ZOOM_OUT_ID, "Zoom Out", true, Some("CmdOrCtrl+-"))?);
    #[cfg(target_os = "macos")]
    let view_menu = view_menu.separator().fullscreen();
    let view_menu = view_menu.build()?;
    let window_menu = SubmenuBuilder::with_id(app, WINDOW_SUBMENU_ID, "Window").minimize().maximize();
    #[cfg(target_os = "macos")]
    let window_menu = window_menu.separator().bring_all_to_front();
    let window_menu = window_menu.build()?;
    let menu = MenuBuilder::new(app);
    #[cfg(target_os = "macos")]
    let menu = menu.item(
        &SubmenuBuilder::new(app, &package.name)
            .about(Some(about))
            .separator()
            .item(&settings)
            .separator()
            .services()
            .separator()
            .hide()
            .hide_others()
            .show_all()
            .separator()
            .quit()
            .build()?,
    );
    let menu = menu.items(&[&file_menu, &edit_menu, &view_menu, &window_menu]);
    let help_menu = SubmenuBuilder::with_id(app, tauri::menu::HELP_SUBMENU_ID, "Help");
    #[cfg(not(target_os = "macos"))]
    let help_menu = help_menu.about_with_text(format!("About {}", package.name), Some(about));
    let menu = menu.item(&help_menu.build()?).build()?;
    app.set_menu(menu)?;
    app.on_menu_event(|app, event| {
        on_menu_item(app, event.id().as_ref());
    });
    Ok(())
}

fn on_menu_item(
    app: &AppHandle,
    id: &str,
) -> bool {
    match id {
        MENU_NEW_CHAT_ID => {
            show_and_focus_main(app);
            let _ = app.emit("app:new-chat", ());
        },
        MENU_SETTINGS_ID => {
            show_and_focus_main(app);
            let _ = app.emit("app:open-preferences", ());
        },
        MENU_ZOOM_IN_ID => {
            crate::zoom::step(app, crate::zoom::Step::In);
        },
        MENU_ZOOM_OUT_ID => {
            crate::zoom::step(app, crate::zoom::Step::Out);
        },
        MENU_ZOOM_RESET_ID => {
            crate::zoom::step(app, crate::zoom::Step::Reset);
        },
        _ => return false,
    }
    true
}

fn submenus(app: &AppHandle) -> AppResult<Vec<tauri::menu::Submenu<tauri::Wry>>> {
    let menu = app.menu().ok_or_else(|| AppError::msg("the app menu is not set up"))?;
    Ok(menu.items().map_err(AppError::msg)?.iter().filter_map(|item| item.as_submenu().cloned()).collect())
}

#[tauri::command]
pub fn menu_titles(app: AppHandle) -> AppResult<Vec<String>> {
    submenus(&app)?.iter().map(|submenu| submenu.text().map_err(AppError::msg)).collect()
}

#[cfg(windows)]
#[tauri::command]
pub fn run_menu_item(
    app: AppHandle,
    id: String,
) -> AppResult<()> {
    if on_menu_item(&app, &id) {
        Ok(())
    } else {
        Err(AppError::msg(format!("no menu item {id}")))
    }
}

#[tauri::command]
pub fn open_menu(
    app: AppHandle,
    window: tauri::Window,
    index: usize,
    left: f64,
    bottom: f64,
) -> AppResult<()> {
    let submenus = submenus(&app)?;
    let submenu = submenus.get(index).ok_or_else(|| AppError::msg(format!("no app menu {index}")))?;
    let zoom = crate::zoom::current(&app);
    window.popup_menu_at(submenu, tauri::LogicalPosition::new(left * zoom, bottom * zoom)).map_err(AppError::msg)
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WindowTheme {
    System,
    Light,
    Dark,
}

#[tauri::command]
pub fn set_window_theme(
    app: AppHandle,
    theme: WindowTheme,
) -> bool {
    let theme = match theme {
        WindowTheme::System => None,
        WindowTheme::Light => Some(tauri::Theme::Light),
        WindowTheme::Dark => Some(tauri::Theme::Dark),
    };
    app.get_webview_window("main").map(|w| w.set_theme(theme).is_ok()).unwrap_or(false)
}
