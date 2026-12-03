//! Optional bearer-token check (`--api-key`).

use rocket::{
    Request,
    http::Status,
    request::{FromRequest, Outcome},
};

/// Managed state. `None` disables authentication.
pub struct ApiKey(pub Option<String>);

/// Request guard that passes when no key is configured or the `Authorization: Bearer` header matches.
pub struct Authorized;

#[rocket::async_trait]
impl<'r> FromRequest<'r> for Authorized {
    type Error = ();

    async fn from_request(request: &'r Request<'_>) -> Outcome<Self, Self::Error> {
        let Some(ApiKey(Some(expected))) = request.rocket().state::<ApiKey>() else {
            return Outcome::Success(Authorized);
        };
        let provided = request
            .headers()
            .get_one("Authorization")
            .and_then(|value| value.strip_prefix("Bearer ").or_else(|| value.strip_prefix("bearer ")))
            .map(str::trim);
        match provided {
            Some(token) if constant_time_eq(token.as_bytes(), expected.as_bytes()) => Outcome::Success(Authorized),
            _ => Outcome::Error((Status::Unauthorized, ())),
        }
    }
}

fn constant_time_eq(
    left: &[u8],
    right: &[u8],
) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.iter().zip(right).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0
}

#[rocket::catch(401)]
pub fn unauthorized() -> (Status, rocket::serde::json::Json<serde_json::Value>) {
    (
        Status::Unauthorized,
        rocket::serde::json::Json(serde_json::json!({
            "error": {
                "message": "Invalid API key",
                "type": "invalid_request_error",
                "param": null,
                "code": "invalid_api_key"
            }
        })),
    )
}

#[cfg(test)]
mod tests {
    use super::constant_time_eq;

    #[test]
    fn compares_keys() {
        assert!(constant_time_eq(b"secret", b"secret"));
        assert!(!constant_time_eq(b"secret", b"secreT"));
        assert!(!constant_time_eq(b"secret", b"secre"));
    }
}
