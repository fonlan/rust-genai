use crate::adapter::inter_stream::InterStreamEvent;
use crate::adapter::openai_resp::OpenAIRespEventDecoder;
use crate::chat::ChatOptionsSet;
use crate::webc::{Event, EventSourceStream};
use crate::{Error, ModelIden, Result};
use std::pin::Pin;
use std::task::{Context, Poll};

pub struct OpenAIRespStreamer {
	inner: EventSourceStream,
	decoder: OpenAIRespEventDecoder,
	/// Emit Start once on Event::Open (transport open).
	started: bool,
}

impl OpenAIRespStreamer {
	pub fn new(inner: EventSourceStream, model_iden: ModelIden, options_set: ChatOptionsSet<'_, '_>) -> Self {
		Self {
			inner,
			decoder: OpenAIRespEventDecoder::new(model_iden, options_set),
			started: false,
		}
	}
}

impl futures::Stream for OpenAIRespStreamer {
	type Item = Result<InterStreamEvent>;

	fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
		if self.decoder.is_done() {
			return Poll::Ready(None);
		}

		while let Poll::Ready(event) = Pin::new(&mut self.inner).poll_next(cx) {
			match event {
				Some(Ok(Event::Open)) => {
					if !self.started {
						self.started = true;
						return Poll::Ready(Some(Ok(InterStreamEvent::Start)));
					}
					continue;
				}
				Some(Ok(Event::Message(message))) => match self.decoder.decode_json(&message.data) {
					Ok(Some(event)) => return Poll::Ready(Some(Ok(event))),
					Ok(None) => continue,
					Err(err) => return Poll::Ready(Some(Err(err))),
				},
				Some(Err(err)) => {
					self.decoder.record_transport_error(err.to_string());
					return Poll::Ready(Some(Err(Error::WebStream {
						model_iden: self.decoder.model_iden().clone(),
						cause: err.to_string(),
						error: err,
					})));
				}
				None => {
					if let Some(end) = self.decoder.finish_on_eof() {
						return Poll::Ready(Some(Ok(end)));
					}
					return Poll::Ready(None);
				}
			}
		}

		Poll::Pending
	}
}
