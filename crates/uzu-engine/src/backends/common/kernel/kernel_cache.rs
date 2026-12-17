use std::{
    collections::{HashMap, hash_map::Entry},
    hash::Hash,
    sync::{Arc, OnceLock},
};

use parking_lot::Mutex;

pub struct KernelCache<K, V> {
    entries: Mutex<HashMap<K, Arc<V>>>,
}

impl<K, V> Default for KernelCache<K, V> {
    fn default() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }
}

impl<K: Eq + Hash, V> KernelCache<K, V> {
    /// NOTE: `create` must not access this cache because it runs while the cache is locked.
    pub fn get_or_try_insert<E>(
        &self,
        key: K,
        create: impl FnOnce() -> Result<V, E>,
    ) -> Result<Arc<V>, E> {
        match self.entries.lock().entry(key) {
            Entry::Occupied(entry) => Ok(Arc::clone(entry.get())),
            Entry::Vacant(entry) => Ok(Arc::clone(entry.insert(Arc::new(create()?)))),
        }
    }
}

pub fn get_or_try_init<T, E>(
    cell: &OnceLock<T>,
    create: impl FnOnce() -> Result<T, E>,
) -> Result<&T, E> {
    if let Some(value) = cell.get() {
        return Ok(value);
    }

    // Stand-in for unstable `OnceLock::get_or_try_init`.
    // This could be called concurrently, but it's safe because it will only store the first one. The only problem is that
    // it drops the rest so we waste their construction work.
    let value = create()?;
    Ok(cell.get_or_init(|| value))
}
