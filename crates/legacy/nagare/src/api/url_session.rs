use std::sync::Mutex;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2_foundation::{
    NSData, NSError, NSHTTPURLResponse, NSMutableURLRequest, NSString, NSURL, NSURLErrorDomain, NSURLErrorTimedOut,
    NSURLResponse, NSURLSession,
};
use reqwest::{Request, Response, header::RETRY_AFTER};
use tokio::sync::oneshot;

use crate::api::Error;

/// Sends a request with `NSURLSession`. BSD sockets, which reqwest uses, do not work on Apple Watch (TN3135).
pub async fn execute(request: Request) -> Result<Response, Error> {
    start(&request)?.await.map_err(|_| Error::Network("URLSession dropped the request".to_string()))?
}

fn start(request: &Request) -> Result<oneshot::Receiver<Result<Response, Error>>, Error> {
    let url = NSURL::URLWithString(&NSString::from_str(request.url().as_str()))
        .ok_or_else(|| Error::Network(format!("invalid url {}", request.url())))?;
    let url_request = NSMutableURLRequest::requestWithURL(&url);
    url_request.setHTTPMethod(&NSString::from_str(request.method().as_str()));
    if let Some(timeout) = request.timeout() {
        url_request.setTimeoutInterval(timeout.as_secs_f64());
    }
    for (name, value) in request.headers() {
        let value = value.to_str().map_err(|error| Error::Network(error.to_string()))?;
        url_request.setValue_forHTTPHeaderField(Some(&NSString::from_str(value)), &NSString::from_str(name.as_str()));
    }
    if let Some(body) = request.body() {
        let bytes = body.as_bytes().ok_or_else(|| Error::Network("streaming body is not supported".to_string()))?;
        url_request.setHTTPBody(Some(&NSData::with_bytes(bytes)));
    }

    let (sender, receiver) = oneshot::channel();
    let sender = Mutex::new(Some(sender));
    let handler = RcBlock::new(move |data: *mut NSData, response: *mut NSURLResponse, error: *mut NSError| {
        // SAFETY: URLSession passes either null or objects that are valid for the duration of the callback.
        let (data, response, error) =
            unsafe { (Retained::retain(data), Retained::retain(response), Retained::retain(error)) };
        if let Some(sender) = sender.lock().ok().and_then(|mut sender| sender.take()) {
            let _ = sender.send(convert(data, response, error));
        }
    });
    let session = NSURLSession::sharedSession();
    // SAFETY: the handler owns everything it captures and only captures a `Send` value.
    let task = unsafe { session.dataTaskWithRequest_completionHandler(&url_request, &handler) };
    task.resume();
    Ok(receiver)
}

fn convert(
    data: Option<Retained<NSData>>,
    response: Option<Retained<NSURLResponse>>,
    error: Option<Retained<NSError>>,
) -> Result<Response, Error> {
    if let Some(error) = error {
        // SAFETY: `NSURLErrorDomain` is a constant string.
        let is_url_error = *error.domain() == *unsafe { NSURLErrorDomain };
        return Err(if is_url_error && error.code() == NSURLErrorTimedOut {
            Error::Timeout
        } else {
            Error::Network(format!("{} ({} {})", error.localizedDescription(), error.domain(), error.code()))
        });
    }
    let response = response
        .and_then(|response| response.downcast::<NSHTTPURLResponse>().ok())
        .ok_or_else(|| Error::Network("URLSession returned no HTTP response".to_string()))?;
    let mut builder = http::Response::builder().status(response.statusCode() as u16);
    if let Some(value) = response.valueForHTTPHeaderField(&NSString::from_str(RETRY_AFTER.as_str())) {
        builder = builder.header(RETRY_AFTER, value.to_string());
    }
    let body = data.map(|data| data.to_vec()).unwrap_or_default();
    builder.body(body).map(Response::from).map_err(|error| Error::Network(error.to_string()))
}
