use std::path::Path;

use iocraft::prelude::*;
use unicode_width::UnicodeWidthStr;
use uzu_engine::{VERSION, backends::selected_backend};

use crate::interactive::components::ApplicationState;

const UZU_CAT_MARK: &str = "(=^･ω･^=)";

fn shortened_cwd() -> Option<String> {
    let current_path = std::env::current_dir().ok()?;
    let home_path = dirs::home_dir();
    let display = match home_path.as_ref().and_then(|home| current_path.strip_prefix(home).ok()) {
        Some(relative) if relative.as_os_str().is_empty() => "~".to_string(),
        Some(relative) => Path::new("~").join(relative).display().to_string(),
        None => current_path.display().to_string(),
    };
    Some(display)
}

#[component]
pub fn Logo(mut hooks: Hooks) -> impl Into<AnyElement<'static>> {
    let state = hooks.use_context::<State<ApplicationState>>();
    let cwd = hooks.use_const(shortened_cwd);
    let version_line = hooks.use_const(|| format!("v{} · {}", VERSION, selected_backend()));
    let (width, _) = hooks.use_terminal_size();
    let theme = state.read().theme().clone();

    let header_title = format!("{UZU_CAT_MARK}  Uzu");
    let show_cwd =
        cwd.as_ref().is_some_and(|dir| header_title.width() + version_line.width() + dir.width() + 8 <= width as usize);

    element! {
        View(
            width: 100pct,
            flex_direction: FlexDirection::Column,
            border_style: BorderStyle::Round,
            border_color: theme.subtitle_color,
            padding_left: theme.padding(),
            padding_right: theme.padding(),
        ) {
            View(
                width: 100pct,
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
            ) {
                View(flex_direction: FlexDirection::Row, column_gap: theme.padding()) {
                    Text(content: header_title, weight: Weight::Bold, color: theme.accent_color)
                    Text(content: version_line, color: theme.subtitle_color)
                }
                #(show_cwd.then(|| element! {
                    Text(content: cwd.clone().unwrap_or_default(), color: theme.subtitle_color)
                }))
            }
            Text(
                content: "/help commands · tab toggle reasoning · ctrl+t transcript · esc stop",
                color: theme.subtitle_color,
            )
        }
    }
}
