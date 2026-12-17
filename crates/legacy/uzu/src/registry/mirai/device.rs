use serde::Serialize;

#[derive(Clone, Serialize)]
pub struct CatalogDevice {
    pub os_name: Option<String>,
    pub cpu_name: Option<String>,
    pub memory_total: Option<i64>,
}

impl CatalogDevice {
    pub fn current() -> Self {
        #[cfg(not(target_family = "wasm"))]
        {
            use sysinfo::{CpuRefreshKind, System};
            let mut system = System::new();
            system.refresh_cpu_specifics(CpuRefreshKind::nothing());
            Self {
                os_name: System::long_os_version(),
                cpu_name: system.cpus().first().map(|cpu| cpu.brand().to_string()),
                memory_total: memory_total().map(|bytes| bytes as i64),
            }
        }
        #[cfg(target_family = "wasm")]
        Self {
            os_name: None,
            cpu_name: None,
            memory_total: memory_total().map(|bytes| bytes as i64),
        }
    }
}

fn memory_total() -> Option<u64> {
    #[cfg(not(target_family = "wasm"))]
    {
        let mut system = sysinfo::System::new();
        system.refresh_memory();
        Some(system.total_memory())
    }
    #[cfg(target_family = "wasm")]
    {
        let navigator = web_sys::window()?.navigator();
        let gib = web_sys::js_sys::Reflect::get(&navigator, &"deviceMemory".into()).ok()?.as_f64()?;
        Some((gib * 1024.0_f64.powi(3)) as u64)
    }
}
