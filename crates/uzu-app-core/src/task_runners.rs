use std::sync::Arc;

pub use shoji::types::{
    model::ModelSpecialization,
    session::{
        classification::{
            ClassificationMessage, ClassificationOutput, ClassificationOutputProbabilities, ClassificationRole,
            ClassificationStats,
        },
        decision::{
            DecisionAnswer, DecisionInput, DecisionOption, DecisionOutput, DecisionQuestion, DecisionResult,
            DecisionStats,
        },
    },
};
use uzu::{engine::Engine, storage::DownloadPhase};

use crate::{
    catalog::{CatalogManager, primary_repo_id},
    error::{AppCoreError, AppCoreResult},
    events::EventBus,
    logging::with_engine_log,
    residency::ResidencyManager,
};

async fn ensure_downloaded_if_applicable(
    engine: &Engine,
    model: &shoji::types::model::Model,
) -> AppCoreResult<()> {
    if model.is_downloadable()
        && !matches!(engine.ready_download_state(model).await?.phase, DownloadPhase::Downloaded {})
    {
        return Err(AppCoreError::ModelNotDownloaded {
            reference: primary_repo_id(model),
        });
    }
    Ok(())
}

pub async fn run_classification(
    engine: &Engine,
    catalog: &CatalogManager,
    residency: &Arc<ResidencyManager>,
    events: &EventBus,
    model_ref: &str,
    messages: Vec<ClassificationMessage>,
) -> AppCoreResult<ClassificationOutput> {
    residency.cancel_idle_timer();
    let _run_guard = residency.run_lock.lock().await;
    let model = catalog.find_model_by_reference(engine, model_ref).await?;
    if !model.is_classification_capable() {
        return Err(AppCoreError::UnsupportedModelKind {
            reference: model.identifier,
            expected: "classification",
        });
    }
    ensure_downloaded_if_applicable(engine, &model).await?;
    residency.evict_any(events).await;
    with_engine_log(async {
        let session = engine.classification(model).await?;
        Ok(session.classify(messages).await?)
    })
    .await
}

pub async fn run_decision(
    engine: &Engine,
    catalog: &CatalogManager,
    residency: &Arc<ResidencyManager>,
    events: &EventBus,
    model_ref: &str,
    input: DecisionInput,
) -> AppCoreResult<DecisionOutput> {
    residency.cancel_idle_timer();
    let _run_guard = residency.run_lock.lock().await;
    let model = catalog.find_model_by_reference(engine, model_ref).await?;
    if !model.specializations.contains(&ModelSpecialization::Decision {}) {
        return Err(AppCoreError::UnsupportedModelKind {
            reference: model.identifier,
            expected: "decision",
        });
    }
    ensure_downloaded_if_applicable(engine, &model).await?;
    residency.evict_any(events).await;
    with_engine_log(async {
        let session = engine.decision(model).await?;
        Ok(session.decide(input).await?)
    })
    .await
}

pub use shoji::types::session::classification::ClassificationMessage as ClassificationInputMessage;
