// Copyright 2025 Google LLC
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

package responses

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/openai/openai-go/v3"
	oairesponses "github.com/openai/openai-go/v3/responses"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/model"

	"google.golang.org/adk/v2/model/openai/internal/shared"
)

func decodeEvent(t *testing.T, body string) oairesponses.ResponseStreamEventUnion {
	t.Helper()
	var evt oairesponses.ResponseStreamEventUnion
	if err := json.Unmarshal([]byte(body), &evt); err != nil {
		t.Fatalf("decodeEvent: %v", err)
	}
	return evt
}

func TestStreamTranslator_TextDelta(t *testing.T) {
	tr := newStreamTranslator()
	event := decodeEvent(t, `{"type":"response.output_text.delta","delta":"chunk"}`)
	resp, err := tr.process(event)
	if err != nil {
		t.Fatalf("process() err = %v", err)
	}
	if resp == nil || resp.Candidates[0].Content.Parts[0].Text != "chunk" {
		t.Fatalf("unexpected translation: %+v", resp)
	}
}

func TestStreamTranslator_RefusalDelta(t *testing.T) {
	tr := newStreamTranslator()
	event := decodeEvent(t, `{"type":"response.refusal.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"I cannot help with that.","sequence_number":1}`)
	resp, err := tr.process(event)
	if err != nil {
		t.Fatalf("process() err = %v", err)
	}
	if resp == nil || len(resp.Candidates) != 1 || len(resp.Candidates[0].Content.Parts) != 1 {
		t.Fatalf("unexpected translation: %+v", resp)
	}
	part := resp.Candidates[0].Content.Parts[0]
	if part.Text != "I cannot help with that." {
		t.Errorf("part.Text = %q, want %q", part.Text, "I cannot help with that.")
	}
	if part.Thought {
		t.Error("part.Thought = true, want false")
	}
}

func TestStreamTranslator_EmptyRefusalDelta(t *testing.T) {
	tr := newStreamTranslator()
	event := decodeEvent(t, `{"type":"response.refusal.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"","sequence_number":1}`)
	resp, err := tr.process(event)
	if err != nil {
		t.Fatalf("process() err = %v", err)
	}
	if resp != nil {
		t.Fatalf("process() response = %+v, want nil", resp)
	}
}

func TestStreamTranslator_FunctionCall(t *testing.T) {
	tr := newStreamTranslator()
	added := decodeEvent(t, `{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_real","name":"lookup"}}`)
	if _, err := tr.process(added); err != nil {
		t.Fatalf("process(added) err = %v", err)
	}
	delta := decodeEvent(t, `{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"city\":\""}`)
	if _, err := tr.process(delta); err != nil {
		t.Fatalf("process(delta) err = %v", err)
	}
	delta = decodeEvent(t, `{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"Paris\"}"}`)
	if _, err := tr.process(delta); err != nil {
		t.Fatalf("process(delta) err = %v", err)
	}
	done := decodeEvent(t, `{"type":"response.function_call_arguments.done","item_id":"fc_1","arguments":""}`)
	resp, err := tr.process(done)
	if err != nil {
		t.Fatalf("process(done) err = %v", err)
	}
	part := resp.Candidates[0].Content.Parts[0]
	if part.FunctionCall == nil || part.FunctionCall.Name != "lookup" {
		t.Fatalf("function call not translated: %+v", part)
	}
	if part.FunctionCall.Args["city"] != "Paris" {
		t.Fatalf("args mismatch: %+v", part.FunctionCall.Args)
	}
	if part.FunctionCall.ID != "call_real" {
		t.Fatalf("call ID mismatch, got %q, want %q", part.FunctionCall.ID, "call_real")
	}
}

// TestStreamTranslator_FunctionCallNameOnlyOnDoneEvent pins where the name may
// come from. The OpenAI API does not put one on the done event, so the SDK no
// longer decodes it and response.output_item.added is the only source. A
// provider that sends the name only on the done event loses it, and a nameless
// call is dropped rather than surfaced, so the loss is silent.
func TestStreamTranslator_FunctionCallNameOnlyOnDoneEvent(t *testing.T) {
	tr := newStreamTranslator()
	done := decodeEvent(t, `{"type":"response.function_call_arguments.done","item_id":"fc_1","name":"lookup","arguments":"{}"}`)
	resp, err := tr.process(done)
	if err != nil {
		t.Fatalf("process(done) err = %v", err)
	}
	part := resp.Candidates[0].Content.Parts[0]
	if part.FunctionCall == nil {
		t.Fatalf("no function call: %+v", part)
	}
	if part.FunctionCall.Name != "" {
		t.Errorf("FunctionCall.Name = %q, want empty: the done event is not a name source", part.FunctionCall.Name)
	}
}

func TestStreamTranslator_WithAggregator(t *testing.T) {
	tr := newStreamTranslator()
	aggregator := llminternal.NewStreamingResponseAggregator()

	events := []oairesponses.ResponseStreamEventUnion{
		decodeEvent(t, `{"type":"response.output_text.delta","delta":"hel"}`),
		decodeEvent(t, `{"type":"response.output_text.delta","delta":"lo"}`),
	}
	var finalText string
	for _, evt := range events {
		resp, err := tr.process(evt)
		if err != nil || resp == nil {
			t.Fatalf("unexpected translator result: resp=%v err=%v", resp, err)
		}
		for llmResp, err := range aggregator.ProcessResponse(context.Background(), resp) {
			if err != nil {
				t.Fatalf("aggregator err = %v", err)
			}
			if !llmResp.Partial && llmResp.Content != nil && len(llmResp.Content.Parts) > 0 {
				finalText += llmResp.Content.Parts[0].Text
			}
		}
	}
	if final := aggregator.Close(); final != nil && final.Content != nil && len(final.Content.Parts) > 0 {
		finalText += final.Content.Parts[0].Text
	}
	if finalText != "hello" {
		t.Fatalf("aggregated text mismatch got=%q", finalText)
	}
}

func TestStreamTranslator_ResponseFailed(t *testing.T) {
	tr := newStreamTranslator()
	event := decodeEvent(t, `{"type":"response.failed","response":{"id":"resp_123","status":"failed","error":{"code":"server_error","message":"the model failed to generate a response"}}}`)
	resp, err := tr.process(event)
	if resp != nil {
		t.Errorf("process() = %+v, want nil alongside the error", resp)
	}
	if !errors.Is(err, shared.ErrResponseFailed) {
		t.Fatalf("process() err = %v, want errors.Is(err, shared.ErrResponseFailed)", err)
	}
	if want := `openai: response failed (id "resp_123", code "server_error"): "the model failed to generate a response"`; err.Error() != want {
		t.Errorf("process() err = %q, want %q", err, want)
	}
}

// TestStreamTranslator_ResponseFailed_PathsAgree pins that one server failure
// reads the same on the blocking path and as a streamed "response.failed".
// Comparing the two texts to each other, not to literals, is what stops them
// drifting apart again.
func TestStreamTranslator_ResponseFailed_PathsAgree(t *testing.T) {
	tests := []struct {
		name    string
		errJSON string
	}{
		{name: "message and code", errJSON: `,"error":{"code":"server_error","message":"upstream exploded"}`},
		{name: "message only", errJSON: `,"error":{"message":"upstream exploded"}`},
		{name: "code only", errJSON: `,"error":{"code":"rate_limit_exceeded"}`},
		{name: "no error object", errJSON: ``},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			event := decodeEvent(t, `{"type":"response.failed","response":{"status":"failed"`+tc.errJSON+`}}`)
			failed := event.AsResponseFailed()

			_, streamErr := newStreamTranslator().process(event)
			_, blockErr := convertResponse(&failed.Response)

			for path, err := range map[string]error{"stream": streamErr, "blocking": blockErr} {
				if !errors.Is(err, shared.ErrResponseFailed) {
					t.Fatalf("%s path err = %v, want errors.Is(err, shared.ErrResponseFailed)", path, err)
				}
			}
			if streamErr.Error() != blockErr.Error() {
				t.Errorf("paths disagree:\n stream   = %q\n blocking = %q", streamErr, blockErr)
			}
		})
	}
}

// TestModel_GenerateStream_CapStopWithNothingIsATruncatedTurn pins that a turn
// the output cap ended before any output reports MAX_TOKENS, rather than an
// error, with the error fields naming it so the ADK's flow keeps the turn.
func TestModel_GenerateStream_CapStopWithNothingIsATruncatedTurn(t *testing.T) {
	responses, err := runStream(t,
		`{"type":"response.incomplete","response":{"id":"r","model":"m","status":"incomplete",`+
			`"incomplete_details":{"reason":"max_output_tokens"},"output":[]}}`)
	if err != nil {
		t.Fatalf("runStream() err = %v, want a truncated turn", err)
	}
	final := responses[len(responses)-1]
	if final.FinishReason != genai.FinishReasonMaxTokens || !final.TurnComplete ||
		final.ErrorCode != string(genai.FinishReasonMaxTokens) {
		t.Errorf("final = %+v, want MAX_TOKENS, complete, with MAX_TOKENS as its error code", final)
	}
}

// newPacedServer serves the given events as a stream, writing each after
// spacing (the first at once) and flushing it, then either ends the stream or,
// with hold set, keeps the connection open and silent until the client leaves
// or the test ends.
func newPacedServer(t *testing.T, spacing time.Duration, hold bool, events ...string) *httptest.Server {
	t.Helper()
	released := make(chan struct{})
	server := newLoopbackServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// The server notices a client leaving only once the request body has
		// been read.
		_, _ = io.Copy(io.Discard, r.Body)
		flusher, _ := w.(http.Flusher)
		for i, evt := range events {
			if i == 0 {
				w.Header().Set("Content-Type", "text/event-stream")
			} else {
				select {
				case <-time.After(spacing):
				case <-r.Context().Done():
					return
				}
			}
			_, _ = fmt.Fprintf(w, "data: %s\n\n", evt)
			flusher.Flush()
		}
		if hold {
			select {
			case <-r.Context().Done():
			case <-released:
			}
			return
		}
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	// Registered after the server's own cleanup, so it runs first and a held
	// handler cannot keep the server's Close waiting.
	t.Cleanup(func() { close(released) })
	return server
}

// streamWithIdleBound streams one request to server from a model with the
// given idle bound, under ctx, handing each response to consume, and returns
// the responses and the first error.
func streamWithIdleBound(
	ctx context.Context,
	server *httptest.Server,
	idle time.Duration,
	consume func(*model.LLMResponse),
) ([]*model.LLMResponse, error) {
	llm := newTestModelWithOptions(openai.ChatModelGPT4oMini, &testClientConfig{
		APIKey:     "test",
		BaseURL:    server.URL + "/v1",
		HTTPClient: server.Client(),
	}, Options{StreamIdleTimeout: idle})
	req := &model.LLMRequest{
		Contents: []*genai.Content{genai.NewContentFromText("Which orchard ships first?", genai.RoleUser)},
	}
	var got []*model.LLMResponse
	var firstErr error
	for resp, err := range llm.GenerateContent(ctx, req, true) {
		if err != nil {
			if firstErr == nil {
				firstErr = err
			}
			continue
		}
		consume(resp)
		got = append(got, resp)
	}
	return got, firstErr
}

// TestModel_GenerateStream_IdleBound pins Options.StreamIdleTimeout: it cuts a
// stream that goes silent, from the request onward, with shared.ErrStreamIdle,
// and counts only time spent waiting on the server, so neither a stream whose
// events keep coming nor a slow consumer trips it, and the caller's own
// cancellation is still reported as the caller's.
func TestModel_GenerateStream_IdleBound(t *testing.T) {
	// Each case gets far longer than its bound to finish, so a bound that
	// never fires fails the case with a context error instead of hanging it.
	const caseDeadline = 10 * time.Second

	t.Run("silent after the first event", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), caseDeadline)
		defer cancel()
		server := newPacedServer(t, 0, true, evCreated)
		got, err := streamWithIdleBound(ctx, server, 50*time.Millisecond, func(*model.LLMResponse) {})
		if !errors.Is(err, shared.ErrStreamIdle) {
			t.Fatalf("err = %v, want %v", err, shared.ErrStreamIdle)
		}
		if want := `(1 event, "response.created")`; !strings.Contains(err.Error(), want) {
			t.Errorf("err = %q, want it to report %s", err, want)
		}
		if len(got) != 0 {
			t.Errorf("got %d responses, want none", len(got))
		}
	})

	t.Run("silent before any event", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), caseDeadline)
		defer cancel()
		server := newPacedServer(t, 0, true)
		_, err := streamWithIdleBound(ctx, server, 50*time.Millisecond, func(*model.LLMResponse) {})
		if !errors.Is(err, shared.ErrStreamIdle) {
			t.Fatalf("err = %v, want %v", err, shared.ErrStreamIdle)
		}
		if !strings.Contains(err.Error(), "(no events)") {
			t.Errorf("err = %q, want it to report no events", err)
		}
	})

	t.Run("events that keep coming outlast the bound", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), caseDeadline)
		defer cancel()
		events := []string{evCreated}
		for range 14 {
			events = append(events, evDelta1, evDelta2)
		}
		events = append(events, evCompleted)
		// Twenty-nine gaps of 25ms: the stream outlasts the bound by half
		// again, and each gap is a twentieth of it, a margin a slow machine
		// does not use up.
		server := newPacedServer(t, 25*time.Millisecond, false, events...)
		got, err := streamWithIdleBound(ctx, server, 500*time.Millisecond, func(*model.LLMResponse) {})
		if err != nil {
			t.Fatalf("err = %v, want none", err)
		}
		if len(got) == 0 || !got[len(got)-1].TurnComplete {
			t.Errorf("last response does not close the turn, want a final response")
		}
	})

	t.Run("a slow consumer does not trip the bound", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), caseDeadline)
		defer cancel()
		// Gaps of a twelfth of the bound, so only the consumer's time, more
		// than twice the bound per partial, could trip it.
		server := newPacedServer(t, 20*time.Millisecond, false, evCreated, evDelta1, evDelta2, evCompleted)
		got, err := streamWithIdleBound(ctx, server, 250*time.Millisecond, func(resp *model.LLMResponse) {
			if resp.Partial {
				time.Sleep(600 * time.Millisecond)
			}
		})
		if err != nil {
			t.Fatalf("err = %v, want none", err)
		}
		if len(got) == 0 || !got[len(got)-1].TurnComplete {
			t.Errorf("last response does not close the turn, want a final response")
		}
	})

	t.Run("the caller's own cancellation is not reported as idle", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
		defer cancel()
		server := newPacedServer(t, 0, true, evCreated)
		_, err := streamWithIdleBound(ctx, server, caseDeadline, func(*model.LLMResponse) {})
		if err == nil || errors.Is(err, shared.ErrStreamIdle) {
			t.Fatalf("err = %v, want the caller's context error", err)
		}
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("err = %v, want it to wrap %v", err, context.DeadlineExceeded)
		}
	})
}
