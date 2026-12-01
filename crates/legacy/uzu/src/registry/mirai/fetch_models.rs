use bon::Builder;
use nagare::api::Endpoint;
use serde::Serialize;

use super::{backend::Backend, types::Response};

#[derive(Serialize, Builder)]
pub struct FetchModels {
    device: CatalogDevice,
    backends: Vec<Backend>,
    #[builder(default)]
    include_traces: bool,
    #[builder(default)]
    show_all: bool,
}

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

pub(crate) fn memory_total() -> Option<u64> {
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

impl Endpoint for FetchModels {
    const PATH: &'static str = "fetch/models";

    type Request = Self;
    type Response = Response;
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn catalog_request_contains_hardware_metadata_but_no_local_paths() {
        let device = CatalogDevice {
            os_name: Some("macOS".to_string()),
            cpu_name: Some("Apple silicon".to_string()),
            memory_total: Some(32_000_000_000),
        };
        let request = FetchModels::builder().device(device).backends(vec![]).build();

        assert_eq!(
            serde_json::to_value(request).unwrap(),
            json!({
                "device": {
                    "os_name": "macOS",
                    "cpu_name": "Apple silicon",
                    "memory_total": 32_000_000_000i64,
                },
                "backends": [],
                "include_traces": false,
                "show_all": false,
            })
        );
    }
}
