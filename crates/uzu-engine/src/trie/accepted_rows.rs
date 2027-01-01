use crate::backends::common::gpu_types::trie::TrieNode as GpuTrieNode;

/// The rows from the root to the last draft token the sampler agrees with. The sampler's output at a row is the next
/// token, so a child is accepted only if it holds exactly that token.
pub fn accepted_rows(
    nodes: &[GpuTrieNode],
    output_tokens: &[u64],
    input_tokens: &[u32],
) -> Vec<usize> {
    let mut rows = Vec::new();
    let mut current = 0;
    loop {
        rows.push(current);
        let Some(next) = matching_child(nodes, input_tokens, current, output_tokens[current]) else {
            return rows;
        };
        current = next;
    }
}

fn matching_child(
    nodes: &[GpuTrieNode],
    input_tokens: &[u32],
    row: usize,
    token: u64,
) -> Option<usize> {
    let end = nodes[row].trie_end as usize;
    let mut child = row + 1;
    while child <= end {
        if nodes[child].parent == row as i32 && u64::from(input_tokens[child]) == token {
            return Some(child);
        }
        child += 1;
    }
    None
}
