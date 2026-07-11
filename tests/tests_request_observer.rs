use bytes::Bytes;
use futures::StreamExt;
use genai::adapter::AdapterKind;
use genai::chat::{ChatMessage, ChatOptions, ChatRequest};
use genai::resolver::{AuthData, Endpoint};
use genai::{Client, Headers, ModelIden, PreparedRequestObserver, ServiceTarget};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

type CapturedRequest = (String, Vec<u8>);

#[tokio::test]
async fn observer_sees_final_request_that_is_sent_once() -> Result<(), Box<dyn std::error::Error>> {
	let listener = TcpListener::bind("127.0.0.1:0").await?;
	let addr = listener.local_addr()?;
	let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
	let request_count = Arc::new(AtomicUsize::new(0));
	let server_capture = Arc::new(Mutex::new(None::<CapturedRequest>));

	let server_count = request_count.clone();
	let server_capture_for_task = server_capture.clone();
	let server = tokio::spawn(async move {
		loop {
			tokio::select! {
				accept = listener.accept() => {
					let (stream, _) = accept.expect("accept local observer fixture connection");
					let request_count = server_count.clone();
					let server_capture = server_capture_for_task.clone();
					tokio::spawn(async move {
						let service = service_fn(move |req: Request<Incoming>| {
							let request_count = request_count.clone();
							let server_capture = server_capture.clone();
							async move {
								request_count.fetch_add(1, Ordering::SeqCst);
								let override_header = req
									.headers()
									.get("x-request-override")
									.and_then(|value| value.to_str().ok())
									.unwrap_or_default()
									.to_string();
								let body = req.into_body().collect().await?.to_bytes().to_vec();
								*server_capture.lock().expect("lock server capture") = Some((override_header, body));

								let response_body = Bytes::from_static(
									b"data: {\"id\":\"chatcmpl-test\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"gpt-test\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
								);
								Ok::<_, hyper::Error>(
									Response::builder()
										.header("content-type", "text/event-stream")
										.body(Full::new(response_body))
										.expect("build fixture response"),
								)
							}
						});
						let io = TokioIo::new(stream);
						let _ = http1::Builder::new().serve_connection(io, service).await;
					});
				}
				_ = &mut shutdown_rx => break,
			}
		}
	});

	let override_url = format!("http://{addr}/v1/chat/completions");
	let override_headers = Headers::from([("content-type", "application/json"), ("x-request-override", "applied")]);
	let client = Client::builder()
		.with_service_target_resolver_fn(move |mut target: ServiceTarget| {
			target.endpoint = Endpoint::from_owned("http://invalid.example/");
			target.auth = AuthData::RequestOverride {
				url: override_url.clone(),
				headers: override_headers.clone(),
			};
			Ok(target)
		})
		.build();

	let observer_capture = Arc::new(Mutex::new(None::<CapturedRequest>));
	let observer_capture_for_callback = observer_capture.clone();
	let observer: PreparedRequestObserver = Arc::new(move |request| {
		let override_header = request
			.headers()
			.get("x-request-override")
			.and_then(|value| value.to_str().ok())
			.unwrap_or_default()
			.to_string();
		let body = request.body().and_then(|body| body.as_bytes()).unwrap_or_default().to_vec();
		*observer_capture_for_callback.lock().expect("lock observer capture") = Some((override_header, body));
	});

	let chat_req = ChatRequest::new(vec![ChatMessage::user("hello")]);
	let options = ChatOptions::default().with_extra_body(json!({"observer_marker": "after-adaptation"}));
	let model = ModelIden::new(AdapterKind::OpenAI, "gpt-test");
	let stream_response = client
		.exec_chat_stream_observed(model, chat_req, Some(&options), Some(observer))
		.await?;
	let _events: Vec<_> = stream_response.stream.collect().await;

	let observed = observer_capture
		.lock()
		.expect("lock observer capture")
		.clone()
		.expect("observer called");
	let received = server_capture
		.lock()
		.expect("lock server capture")
		.clone()
		.expect("server received request");
	assert_eq!(
		observed, received,
		"observer must see the exact request bytes and override header sent to the server"
	);
	assert_eq!(observed.0, "applied");
	let body: Value = serde_json::from_slice(&observed.1)?;
	assert_eq!(body["observer_marker"], "after-adaptation");
	assert_eq!(
		request_count.load(Ordering::SeqCst),
		1,
		"the prepared request must be sent exactly once"
	);

	let _ = shutdown_tx.send(());
	server.await?;
	Ok(())
}
