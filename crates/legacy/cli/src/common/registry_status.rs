use uzu::{
    engine::{Engine, EngineError},
    registry::mirai::{OfflineReason, RegistryMode},
};

/// What to tell the user about where the model catalog came from, when it is not the registry server.
pub async fn registry_status(engine: &Engine) -> Option<String> {
    describe(engine.registry_mode().await)
}

fn describe(mode: Result<Option<RegistryMode>, EngineError>) -> Option<String> {
    match mode {
        Ok(None | Some(RegistryMode::Online {})) => None,
        Ok(Some(RegistryMode::Offline {
            reason: OfflineReason::Unreachable {
                ..
            },
        })) => Some("Offline".to_string()),
        Ok(Some(RegistryMode::Offline {
            reason: OfflineReason::Failed {
                message,
            },
        })) => Some(format!("Offline (error fetching registry: {message})")),
        Err(error) => Some(format!("Offline, no model catalog ({error})")),
    }
}

#[cfg(test)]
mod tests {
    use uzu::registry::RegistryError;

    use super::*;

    #[test]
    fn only_a_catalog_from_the_server_goes_unmentioned() {
        assert_eq!(describe(Ok(None)), None);
        assert_eq!(describe(Ok(Some(RegistryMode::Online {}))), None);
        let offline = |reason| {
            describe(Ok(Some(RegistryMode::Offline {
                reason,
            })))
        };
        assert_eq!(
            offline(OfflineReason::Unreachable {
                message: "connection refused".to_string()
            }),
            Some("Offline".to_string())
        );
        assert_eq!(
            offline(OfflineReason::Failed {
                message: "HTTP 500".to_string()
            }),
            Some("Offline (error fetching registry: HTTP 500)".to_string())
        );
        let error = RegistryError::UnableToGetModels {
            message: "nothing saved".to_string(),
        };
        assert_eq!(
            describe(Err(error.into())),
            Some("Offline, no model catalog (Unable to get models: nothing saved)".to_string())
        );
    }
}
