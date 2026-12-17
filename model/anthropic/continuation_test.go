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
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"google.golang.org/genai"

	adkconverters "google.golang.org/adk/v2/internal/llminternal/converters"
	"google.golang.org/adk/v2/model"
)

// continuationTestStream is a complete one-word answer, enough for a call to
// finish so the request body it sent can be read.
const continuationTestStream = "event: message_start\n" +
	`data: {"type":"message_start","message":{"id":"msg_test","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":1}}}` + "\n\n" +
	"event: content_block_start\n" +
	`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\n" +
	"event: content_block_delta\n" +
	`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Done."}}` + "\n\n" +
	"event: content_block_stop\n" +
	`data: {"type":"content_block_stop","index":0}` + "\n\n" +
	"event: message_delta\n" +
	`data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}` + "\n\n" +
	"event: message_stop\n" +
	`data: {"type":"message_stop"}` + "\n\n"

// TestGenerateContent_ContinuesAfterAModelTurn reads the messages that left the
// process: a request whose history ends on a model turn ends on a user message
// of ADK's continuation prompt, the one ADK's flow added itself before
// v2.10.0, and a request ending on a user turn gets nothing added.
func TestGenerateContent_ContinuesAfterAModelTurn(t *testing.T) {
	question := genai.NewContentFromText("When does the ferry leave?", genai.RoleUser)
	tests := []struct {
		name     string
		contents []*genai.Content
		wantLast string
	}{
		{
			name:     "ends on a model turn",
			contents: []*genai.Content{question, genai.NewContentFromText("At nine.", genai.RoleModel)},
			wantLast: adkconverters.ContinuationPrompt,
		},
		{
			name: "ends on a user turn",
			contents: []*genai.Content{
				question,
				genai.NewContentFromText("At nine.", genai.RoleModel),
				genai.NewContentFromText("And the last one?", genai.RoleUser),
			},
			wantLast: "And the last one?",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var body []byte
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				raw, err := io.ReadAll(r.Body)
				if err != nil {
					t.Errorf("reading request body: %v", err)
				}
				body = raw
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, continuationTestStream)
			}))
			t.Cleanup(server.Close)
			llm, err := NewModel(t.Context(), "claude-test", &Config{
				Variant: VariantAnthropicAPI,
				APIKey:  "test-key",
				BaseURL: server.URL,
			})
			if err != nil {
				t.Fatalf("NewModel() err = %v", err)
			}

			for _, err := range llm.GenerateContent(t.Context(), &model.LLMRequest{Contents: tt.contents}, true) {
				if err != nil {
					t.Fatalf("GenerateContent() err = %v", err)
				}
			}

			var payload struct {
				Messages []struct {
					Role    string `json:"role"`
					Content []struct {
						Type string `json:"type"`
						Text string `json:"text"`
					} `json:"content"`
				} `json:"messages"`
			}
			if err := json.Unmarshal(body, &payload); err != nil {
				t.Fatalf("json.Unmarshal(request body) err = %v\n%s", err, body)
			}
			if len(payload.Messages) == 0 {
				t.Fatalf("request carried no messages:\n%s", body)
			}
			last := payload.Messages[len(payload.Messages)-1]
			if last.Role != "user" || len(last.Content) == 0 || last.Content[len(last.Content)-1].Text != tt.wantLast {
				t.Errorf("last message = %+v, want a user message ending on %q", last, tt.wantLast)
			}
		})
	}
}
