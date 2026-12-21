import definitions;
import generated.kv_cache_update;

[[Kernel]] [[Public]]
[[Precondition("new", "head_dim.is_multiple_of(4) && backend_opaque_layout == 0")]]
[[Precondition("encode", "copy_count as usize <= copies.len()")]]
func KVCacheUpdate(
  Ptr<uint, Access.ReadWrite> in_place_k_codes,
  [[Optional("!keys_only")]] Ptr<uint, Access.ReadWrite> in_place_v_codes,
  Ptr<uint16_t, Access.ReadWrite> in_place_k_scales,
  [[Optional("!keys_only")]] Ptr<uint16_t, Access.ReadWrite> in_place_v_scales,
  [[Constant]] Ptr<Copy, Access.Read> copies,
  uint copy_count,
  uint copies_per_group,
  [[Axis("num_kv_heads * head_dim / 4", "256")]] uint word,
  [[Specialize]] uint head_dim,
  [[Specialize]] uint num_kv_heads,
  [[Specialize]] uint backend_opaque_layout,
  [[Specialize]] bool keys_only,
) {
  let row_words = num_kv_heads * head_dim / 4;
  for (uint index = 0; index < copy_count; index++) {
    let copy = copies[index];
    let source = copy.source * row_words + word;
    let destination = copy.destination * row_words + word;
    in_place_k_codes[destination] = in_place_k_codes[source];
    if (!keys_only) {
      in_place_v_codes[destination] = in_place_v_codes[source];
    }
    if (word < num_kv_heads) {
      let scale_source = copy.source * num_kv_heads + word;
      let scale_destination = copy.destination * num_kv_heads + word;
      in_place_k_scales[scale_destination] = in_place_k_scales[scale_source];
      if (!keys_only) {
        in_place_v_scales[scale_destination] = in_place_v_scales[scale_source];
      }
    }
  }
}
