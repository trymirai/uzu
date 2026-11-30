use super::*;

#[tokio::test]
async fn response_stream_enforces_limit_without_content_length() {
    for (limit, accepted) in [(4, true), (3, false)] {
        let chunks = futures_util::stream::iter([Ok::<_, std::io::Error>(b"ab".to_vec()), Ok(b"cd".to_vec())]);
        let response = reqwest::Response::from(http::Response::new(reqwest::Body::wrap_stream(chunks)));
        assert_eq!(response.content_length(), None);
        let result = read_response(response, limit).await;
        if accepted {
            assert_eq!(result.unwrap(), b"abcd");
        } else {
            assert!(result.unwrap_err().contains("exceeds the 3 bytes"));
        }
    }
}

#[tokio::test]
async fn data_url_image_loads_without_a_file() {
    assert_eq!(load_url("data:image/png;base64,aGVsbG8=").await.unwrap(), b"hello");

    for url in ["data:image/png;base64", "data:image/png,hello", "data:image/png;base64,***", "photo.png"] {
        assert!(load_url(url).await.is_err(), "url: {url}");
    }
}
