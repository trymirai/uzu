#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

#[cfg(windows)]
mod app;
#[cfg(windows)]
mod d2d_renderer;
mod error;
mod svg_path;
#[cfg(windows)]
mod uia;
#[cfg(windows)]
mod window;

#[cfg(windows)]
fn main() -> crate::error::WindowsAppResult<()> {
    crate::window::run()
}

#[cfg(not(windows))]
fn main() {}
