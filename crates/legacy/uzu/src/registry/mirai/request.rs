use bon::Builder;
use nagare::api::Endpoint;
use serde::Serialize;

use super::{backend::Backend, device::CatalogDevice};

#[derive(Serialize, Builder)]
pub struct FetchModels {
    device: CatalogDevice,
    backends: Vec<Backend>,
    #[builder(default)]
    include_traces: bool,
    #[builder(default)]
    show_all: bool,
}

impl Endpoint for FetchModels {
    const PATH: &'static str = "fetch/models";

    type Request = Self;
    // Kept as received: the offline copy must hold what the server said, not what this version understood.
    type Response = serde_json::Value;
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
