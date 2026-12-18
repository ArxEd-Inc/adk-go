// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package anthropic

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

// streamEndEvent formats one server-sent event of a Messages stream.
func streamEndEvent(eventType, data string) string {
	return "event: " + eventType + "\ndata: " + data + "\n\n"
}

// The events of one short streamed message, in the order the API sends them.
var (
	streamEndMessageStart = streamEndEvent("message_start",
		`{"type":"message_start","message":{"id":"msg_orchard","type":"message","role":"assistant","model":"claude-test",`+
			`"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":9,"output_tokens":1}}}`)
	streamEndBlockStart = streamEndEvent("content_block_start",
		`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`)
	streamEndTextDelta = streamEndEvent("content_block_delta",
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Twelve crates."}}`)
	streamEndBlockStop    = streamEndEvent("content_block_stop", `{"type":"content_block_stop","index":0}`)
	streamEndMessageDelta = streamEndEvent("message_delta",
		`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":4}}`)
	streamEndMessageStop = streamEndEvent("message_stop", `{"type":"message_stop"}`)
)

// newCannedStreamServer answers every request with the given stream body and
// then closes the stream cleanly.
func newCannedStreamServer(t *testing.T, body string) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(server.Close)
	return server
}

// generateFromCannedStream sends one request to a server answering with the
// given stream body, streaming or not, and returns the responses and the
// first error.
func generateFromCannedStream(t *testing.T, body string, stream bool) ([]*model.LLMResponse, error) {
	t.Helper()
	server := newCannedStreamServer(t, body)
	llm, err := NewModel(t.Context(), "claude-test", &Config{
		Variant: VariantAnthropicAPI,
		APIKey:  "test-key",
		BaseURL: server.URL,
	})
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	req := &model.LLMRequest{
		Contents: []*genai.Content{genai.NewContentFromText("How many crates fit on the cart?", "user")},
	}
	var responses []*model.LLMResponse
	var firstErr error
	for resp, err := range llm.GenerateContent(t.Context(), req, stream) {
		if err != nil {
			if firstErr == nil {
				firstErr = err
			}
			continue
		}
		responses = append(responses, resp)
	}
	return responses, firstErr
}

// TestStreamThatClosesBeforeMessageStopFails pins that a stream which closes
// cleanly before message_stop, the event that ends every message, fails with
// ErrStreamClosedEarly rather than returning what arrived as a finished
// answer, for streaming and non-streaming callers alike. A streaming caller
// keeps the partial responses that arrived; neither gets a final response.
func TestStreamThatClosesBeforeMessageStopFails(t *testing.T) {
	tests := []struct {
		name         string
		body         string
		wantPartial  string
		wantProgress string
	}{
		{
			name:         "after a text delta",
			body:         streamEndMessageStart + streamEndBlockStart + streamEndTextDelta,
			wantPartial:  "Twelve crates.",
			wantProgress: `(3 events, last "content_block_delta")`,
		},
		{
			name:         "with no events at all",
			wantProgress: "(no events)",
		},
		{
			name: "after message_delta",
			body: streamEndMessageStart + streamEndBlockStart + streamEndTextDelta + streamEndBlockStop +
				streamEndMessageDelta,
			wantPartial:  "Twelve crates.",
			wantProgress: `(5 events, last "message_delta")`,
		},
	}
	for _, tc := range tests {
		for _, stream := range []bool{true, false} {
			name := tc.name + "/non-streaming"
			if stream {
				name = tc.name + "/streaming"
			}
			t.Run(name, func(t *testing.T) {
				responses, err := generateFromCannedStream(t, tc.body, stream)
				if !errors.Is(err, ErrStreamClosedEarly) {
					t.Fatalf("GenerateContent err = %v, want %v", err, ErrStreamClosedEarly)
				}
				if !strings.Contains(err.Error(), tc.wantProgress) {
					t.Errorf("err = %q, want it to report %s", err, tc.wantProgress)
				}
				var partialText string
				for i, resp := range responses {
					if !resp.Partial || resp.TurnComplete {
						t.Errorf("response %d Partial, TurnComplete = %v, %v, want true, false",
							i, resp.Partial, resp.TurnComplete)
						continue
					}
					partialText += resp.Content.Parts[0].Text
				}
				wantPartial := tc.wantPartial
				if !stream {
					wantPartial = ""
				}
				if partialText != wantPartial {
					t.Errorf("partial text = %q, want %q", partialText, wantPartial)
				}
			})
		}
	}
}

// TestCompleteStreamEndsWithAFinalResponse pins the other side of
// TestStreamThatClosesBeforeMessageStopFails: a stream that reaches
// message_stop still ends with a final response that closes the turn.
func TestCompleteStreamEndsWithAFinalResponse(t *testing.T) {
	body := streamEndMessageStart + streamEndBlockStart + streamEndTextDelta + streamEndBlockStop +
		streamEndMessageDelta + streamEndMessageStop
	for _, stream := range []bool{true, false} {
		name := "non-streaming"
		if stream {
			name = "streaming"
		}
		t.Run(name, func(t *testing.T) {
			responses, err := generateFromCannedStream(t, body, stream)
			if err != nil {
				t.Fatalf("GenerateContent err = %v", err)
			}
			if len(responses) == 0 {
				t.Fatal("got no responses, want a final one")
			}
			final := responses[len(responses)-1]
			if final.Partial || !final.TurnComplete {
				t.Errorf("last response Partial, TurnComplete = %v, %v, want false, true", final.Partial, final.TurnComplete)
			}
			if text := final.Content.Parts[0].Text; text != "Twelve crates." {
				t.Errorf("final text = %q, want %q", text, "Twelve crates.")
			}
		})
	}
}
