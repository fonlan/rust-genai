use bytes::Bytes;
use futures::StreamExt;
use genai::adapter::AdapterKind;
use genai::chat::{ChatMessage, ChatOptions, ChatRequest};
use genai::resolver::{AuthData, Endpoint};
use genai::{Client, Headers, ModelIden, PreparedRequestObserver, ResponseHeadObserver, ServiceTarget};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

type CapturedRequest = (String, Vec<u8>);

#[derive(Clone, Debug, Eq, PartialEq)]
struct CapturedResponseHead {
	status: u16,
	version: String,
	marker: String,
	set_cookie: String,
}

struct FixtureServer {
	addr: SocketAddr,
	request_count: Arc<AtomicUsize>,
	server_capture: Arc<Mutex<Option<CapturedRequest>>>,
	shutdown_tx: oneshot::Sender<()>,
	task: JoinHandle<()>,
}

async fn spawn_fixture(
	status: StatusCode,
	content_type: &'static str,
	body: Bytes,
) -> Result<FixtureServer, Box<dyn std::error::Error>> {
	let listener = TcpListener::bind("127.0.0.1:0").await?;
	let addr = listener.local_addr()?;
	let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
	let request_count = Arc::new(AtomicUsize::new(0));
	let server_capture = Arc::new(Mutex::new(None::<CapturedRequest>));

	let server_count = request_count.clone();
	let server_capture_for_task = server_capture.clone();
	let task = tokio::spawn(async move {
		loop {
			tokio::select! {
				accept = listener.accept() => {
					let (stream, _) = accept.expect("accept local observer fixture connection");
					let request_count = server_count.clone();
					let server_capture = server_capture_for_task.clone();
					let response_body = body.clone();
					tokio::spawn(async move {
						let service = service_fn(move |req: Request<Incoming>| {
							let request_count = request_count.clone();
							let server_capture = server_capture.clone();
							let response_body = response_body.clone();
							async move {
								request_count.fetch_add(1, Ordering::SeqCst);
								let override_header = req
									.headers()
									.get("x-request-override")
									.and_then(|value| value.to_str().ok())
									.unwrap_or_default()
									.to_string();
								let request_body = req.into_body().collect().await?.to_bytes().to_vec();
								*server_capture.lock().expect("lock server capture") =
									Some((override_header, request_body));

								Ok::<_, hyper::Error>(
									Response::builder()
										.status(status)
										.header("content-type", content_type)
										.header("x-response-observer", "captured")
										.header("set-cookie", "session=fixture-secret")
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

	Ok(FixtureServer {
		addr,
		request_count,
		server_capture,
		shutdown_tx,
		task,
	})
}

fn fixture_client(addr: SocketAddr) -> Client {
	let override_url = format!("http://{addr}/v1/chat/completions");
	let override_headers = Headers::from([("content-type", "application/json"), ("x-request-override", "applied")]);
	Client::builder()
		.with_service_target_resolver_fn(move |mut target: ServiceTarget| {
			target.endpoint = Endpoint::from_owned("http://invalid.example/");
			target.auth = AuthData::RequestOverride {
				url: override_url.clone(),
				headers: override_headers.clone(),
			};
			Ok(target)
		})
		.build()
}

fn response_observer(capture: Arc<Mutex<Option<CapturedResponseHead>>>) -> ResponseHeadObserver {
	Arc::new(move |response| {
		let marker = response
			.headers()
			.get("x-response-observer")
			.and_then(|value| value.to_str().ok())
			.unwrap_or_default()
			.to_string();
		let set_cookie = response
			.headers()
			.get("set-cookie")
			.and_then(|value| value.to_str().ok())
			.unwrap_or_default()
			.to_string();
		*capture.lock().expect("lock response observer capture") = Some(CapturedResponseHead {
			status: response.status().as_u16(),
			version: format!("{:?}", response.version()),
			marker,
			set_cookie,
		});
	})
}

#[tokio::test]
async fn observers_see_final_request_and_success_response_head_sent_once() -> Result<(), Box<dyn std::error::Error>> {
	let response_body = Bytes::from_static(
		b"data: {\"id\":\"chatcmpl-test\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"gpt-test\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
	);
	let fixture = spawn_fixture(StatusCode::OK, "text/event-stream", response_body).await?;
	let client = fixture_client(fixture.addr);

	let observer_capture = Arc::new(Mutex::new(None::<CapturedRequest>));
	let observer_capture_for_callback = observer_capture.clone();
	let request_observer: PreparedRequestObserver = Arc::new(move |request| {
		let override_header = request
			.headers()
			.get("x-request-override")
			.and_then(|value| value.to_str().ok())
			.unwrap_or_default()
			.to_string();
		let body = request.body().and_then(|body| body.as_bytes()).unwrap_or_default().to_vec();
		*observer_capture_for_callback.lock().expect("lock observer capture") = Some((override_header, body));
	});
	let response_capture = Arc::new(Mutex::new(None));

	let chat_req = ChatRequest::new(vec![ChatMessage::user("hello")]);
	let options = ChatOptions::default().with_extra_body(json!({"observer_marker": "after-adaptation"}));
	let model = ModelIden::new(AdapterKind::OpenAI, "gpt-test");
	let stream_response = client
		.exec_chat_stream_observed_with_response(
			model,
			chat_req,
			Some(&options),
			Some(request_observer),
			Some(response_observer(response_capture.clone())),
		)
		.await?;
	let _events: Vec<_> = stream_response.stream.collect().await;

	let observed = observer_capture
		.lock()
		.expect("lock observer capture")
		.clone()
		.expect("request observer called");
	let received = fixture
		.server_capture
		.lock()
		.expect("lock server capture")
		.clone()
		.expect("server received request");
	assert_eq!(observed, received);
	assert_eq!(observed.0, "applied");
	let body: Value = serde_json::from_slice(&observed.1)?;
	assert_eq!(body["observer_marker"], "after-adaptation");
	assert_eq!(
		response_capture.lock().expect("lock response capture").clone(),
		Some(CapturedResponseHead {
			status: 200,
			version: "HTTP/1.1".to_string(),
			marker: "captured".to_string(),
			set_cookie: "session=fixture-secret".to_string(),
		})
	);
	assert_eq!(fixture.request_count.load(Ordering::SeqCst), 1);

	let _ = fixture.shutdown_tx.send(());
	fixture.task.await?;
	Ok(())
}

#[tokio::test]
async fn response_observer_captures_non_success_head_before_error_body() -> Result<(), Box<dyn std::error::Error>> {
	let fixture = spawn_fixture(
		StatusCode::BAD_GATEWAY,
		"application/json",
		Bytes::from_static(b"{\"error\":\"upstream failed\"}"),
	)
	.await?;
	let client = fixture_client(fixture.addr);
	let response_capture = Arc::new(Mutex::new(None));
	let stream_response = client
		.exec_chat_stream_observed_with_response(
			ModelIden::new(AdapterKind::OpenAI, "gpt-test"),
			ChatRequest::new(vec![ChatMessage::user("hello")]),
			None,
			None,
			Some(response_observer(response_capture.clone())),
		)
		.await?;
	let events: Vec<_> = stream_response.stream.collect().await;

	assert!(events.iter().any(Result::is_err));
	assert_eq!(
		response_capture
			.lock()
			.expect("lock non-success response capture")
			.as_ref()
			.map(|head| head.status),
		Some(502)
	);
	assert_eq!(fixture.request_count.load(Ordering::SeqCst), 1);

	let _ = fixture.shutdown_tx.send(());
	fixture.task.await?;
	Ok(())
}

#[tokio::test]
async fn response_observer_captures_head_before_stream_decode_failure() -> Result<(), Box<dyn std::error::Error>> {
	let fixture = spawn_fixture(
		StatusCode::OK,
		"text/event-stream",
		Bytes::from_static(b"data: not-json\n\n"),
	)
	.await?;
	let client = fixture_client(fixture.addr);
	let response_capture = Arc::new(Mutex::new(None));
	let stream_response = client
		.exec_chat_stream_observed_with_response(
			ModelIden::new(AdapterKind::OpenAI, "gpt-test"),
			ChatRequest::new(vec![ChatMessage::user("hello")]),
			None,
			None,
			Some(response_observer(response_capture.clone())),
		)
		.await?;
	let events: Vec<_> = stream_response.stream.collect().await;

	assert!(events.iter().any(Result::is_err));
	assert_eq!(
		response_capture
			.lock()
			.expect("lock decode-failure response capture")
			.as_ref()
			.map(|head| head.status),
		Some(200)
	);
	assert_eq!(fixture.request_count.load(Ordering::SeqCst), 1);

	let _ = fixture.shutdown_tx.send(());
	fixture.task.await?;
	Ok(())
}
