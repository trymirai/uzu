use crate::backends::common::gpu_types::{ring::RingParams, trie::TrieNode};

/// The position of cache row `i`, in the frame where suffix row `j` sits at `suffix_position + j` (or at its trie
/// height past `suffix_position`).
pub fn key_position(
    ring_params: Option<RingParams>,
    trie: Option<*const TrieNode>,
    prefix_length: u32,
    suffix_position: u32,
    i: u32,
) -> u32 {
    if i >= prefix_length {
        let key_position_in_suffix = i - prefix_length;
        match trie {
            Some(trie) => suffix_position + unsafe { (*trie.add(key_position_in_suffix as usize)).height },
            None => suffix_position + key_position_in_suffix,
        }
    } else if let Some(ring_params) = ring_params {
        (prefix_length + i - ring_params.ring_offset) % prefix_length
    } else {
        i
    }
}

pub fn should_use_key(
    ring_params: Option<RingParams>,
    trie: Option<*const TrieNode>,
    sliding_window_size: Option<u32>,
    q_seq_idx: u32,
    prefix_length: u32,
    suffix_position: u32,
    query_position: u32,
    i: u32,
    is_causal: bool,
) -> bool {
    let mut use_key = true;
    let key_position = key_position(ring_params, trie, prefix_length, suffix_position, i);

    if i >= prefix_length {
        // We're in the suffix
        let key_position_in_suffix = i - prefix_length;

        if let Some(trie) = trie {
            let trie_node = unsafe { &*trie.add(key_position_in_suffix as usize) };
            if is_causal {
                use_key &= q_seq_idx >= trie_node.trie_start && q_seq_idx <= trie_node.trie_end;
            }
        } else if is_causal {
            use_key &= key_position_in_suffix <= q_seq_idx;
        }
    } else if let Some(ring_params) = ring_params {
        // Ring also skips entries that aren't filled yet
        use_key &= key_position < ring_params.ring_length;
    }

    if let Some(sliding_window_size) = sliding_window_size {
        if is_causal {
            use_key &= key_position <= query_position && (query_position - key_position) < sliding_window_size;
        } else if key_position <= query_position {
            use_key &= (query_position - key_position) <= sliding_window_size / 2;
        } else {
            use_key &= (key_position - query_position) <= sliding_window_size / 2;
        }
    }

    use_key
}
