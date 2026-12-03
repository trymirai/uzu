use std::{path::PathBuf, sync::OnceLock};

use jni::{
    EnvUnowned,
    errors::ThrowRuntimeExAndDefault,
    jni_mangle,
    objects::{JObject, JString},
};

static HOME_PATH: OnceLock<PathBuf> = OnceLock::new();

#[derive(Debug, thiserror::Error)]
enum InitializeError {
    #[error(transparent)]
    Jni(#[from] jni::errors::Error),
    #[error("uzu is already initialized in this process")]
    AlreadyInitialized,
}

pub fn home_path() -> Option<PathBuf> {
    HOME_PATH.get().cloned()
}

#[jni_mangle("com.trymirai.uzu.UzuInitializer")]
pub fn native_initialize<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _initializer: JObject<'caller>,
    context: JObject<'caller>,
    home_path: JString<'caller>,
) {
    unowned_env
        .with_env(|env| -> Result<(), InitializeError> {
            let home_path = PathBuf::from(home_path.try_to_string(env)?);
            let java_vm = env.get_java_vm()?.get_raw();
            let global_context = env.new_global_ref(&context)?;
            rustls_platform_verifier::android::init_with_env(env, context)?;
            HOME_PATH.set(home_path).map_err(|_| InitializeError::AlreadyInitialized)?;
            // SAFETY: the VM lives as long as the process and the global reference is leaked, so both pointers stay
            // valid; HOME_PATH.set above succeeds once per process, so this is the only call.
            unsafe { ndk_context::initialize_android_context(java_vm.cast(), global_context.into_raw().cast()) };
            Ok(())
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}
