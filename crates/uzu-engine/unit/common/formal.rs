//! Golden vectors printed by the proved Lean definitions in `formal/`. Running the engine's own functions on them ties
//! the Lean model to the code: a change on either side fails a test. Regenerate with `lake exe vectors > vectors.txt`.
const VECTORS: &str = include_str!("../../../../formal/vectors.txt");
/// What compiled kernels do according to our definition of AIR. Regenerate with `lake exe airvectors > air_vectors.txt`.
const AIR_VECTORS: &str = include_str!("../../../../formal/air_vectors.txt");

/// The `|`-separated fields of every vector called `name`, in file order.
pub fn formal_vectors(name: &str) -> Vec<Vec<Vec<u64>>> {
    let vectors: Vec<Vec<Vec<u64>>> = VECTORS
        .lines()
        .chain(AIR_VECTORS.lines())
        .filter_map(|line| line.strip_prefix(name)?.strip_prefix(' '))
        .map(|fields| {
            fields
                .split('|')
                .map(|field| field.split_whitespace().map(|number| number.parse().expect("number")).collect())
                .collect()
        })
        .collect();
    assert!(!vectors.is_empty(), "no formal vectors called {name}");
    vectors
}
