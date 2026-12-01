use super::*;

#[test]
fn data_url_image_loads_without_a_file() {
    assert_eq!(decode_data_url("data:image/png;base64,aGVsbG8=").unwrap(), b"hello");

    for url in ["data:image/png;base64", "data:image/png,hello", "data:image/png;base64,***", "photo.png"] {
        assert!(decode_data_url(url).is_err(), "url: {url}");
    }
}
