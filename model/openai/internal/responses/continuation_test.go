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

package responses

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/openai/openai-go/v3"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal/converters"
	"google.golang.org/adk/v2/model"
)

// TestGenerateContent_ContinuesAfterAModelTurn sends requests ending on each
// kind of turn and reads the input items that left the process: a request
// ending on anything but a user turn gets one user message of
// converters.ContinuationPrompt as its last item, and one ending on a user
// turn gets none.
func TestGenerateContent_ContinuesAfterAModelTurn(t *testing.T) {
	question := genai.NewContentFromText("When does the ferry leave?", genai.RoleUser)
	tests := []struct {
		name     string
		contents []*genai.Content
		// wantItems counts the input items sent, the continuation included.
		wantItems        int
		wantContinuation bool
	}{
		{
			name:             "ends on an assistant message",
			contents:         []*genai.Content{question, genai.NewContentFromText("At nine.", genai.RoleModel)},
			wantItems:        3,
			wantContinuation: true,
		},
		{
			// The model turn's only part is reasoning this package drops, so
			// the turn converts to nothing; the continuation still follows it.
			name: "ends on a model turn of dropped reasoning",
			contents: []*genai.Content{question, {Role: string(genai.RoleModel), Parts: []*genai.Part{
				{Text: "checking the timetable", Thought: true},
			}}},
			wantItems:        2,
			wantContinuation: true,
		},
		{
			name: "ends on a function call",
			contents: []*genai.Content{question, {Role: string(genai.RoleModel), Parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{ID: "call_1", Name: "timetable", Args: map[string]any{"route": "north"}}},
			}}},
			wantItems:        3,
			wantContinuation: true,
		},
		{
			name: "ends on a user turn",
			contents: []*genai.Content{
				question,
				genai.NewContentFromText("At nine.", genai.RoleModel),
				genai.NewContentFromText("And the last one?", genai.RoleUser),
			},
			wantItems: 3,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Room past the slice's end shows whether the continuation was
			// appended into the caller's backing array.
			contents := make([]*genai.Content, len(tt.contents), len(tt.contents)+1)
			copy(contents, tt.contents)
			req := &model.LLMRequest{Contents: contents}

			input := sentInput(t, req)

			if len(input) != tt.wantItems {
				t.Fatalf("input items sent = %d, want %d:\n%s", len(input), tt.wantItems, input)
			}
			last := string(input[len(input)-1])
			if got := isContinuation(t, last); got != tt.wantContinuation {
				t.Errorf("last input item is the continuation = %v, want %v:\n%s", got, tt.wantContinuation, last)
			}
			if got := strings.Count(fmt.Sprintf("%s", input), converters.ContinuationPrompt); got > 1 {
				t.Errorf("continuation sent %d times, want at most once", got)
			}
			if len(req.Contents) != len(tt.contents) {
				t.Errorf("caller's contents = %d after the call, want %d", len(req.Contents), len(tt.contents))
			}
			if extra := req.Contents[:cap(req.Contents)][len(tt.contents)]; extra != nil {
				t.Errorf("caller's backing array holds %v past its length, want nothing written there", extra)
			}
		})
	}
}

// sentInput calls GenerateContent with req and returns the input items of the
// request body that reached the server.
func sentInput(t *testing.T, req *model.LLMRequest) []json.RawMessage {
	t.Helper()
	var body []byte
	server := newLoopbackServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("reading request body: %v", err)
		}
		body = raw
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, bodyCompleted)
	}))
	llm := newTestModel(openai.ChatModelGPT4oMini, &testClientConfig{
		APIKey:     "test",
		BaseURL:    server.URL + "/v1",
		HTTPClient: server.Client(),
	})
	for _, err := range llm.GenerateContent(t.Context(), req, false) {
		if err != nil {
			t.Fatalf("GenerateContent() err = %v", err)
		}
	}
	var payload struct {
		Input []json.RawMessage `json:"input"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("json.Unmarshal(request body) err = %v\n%s", err, body)
	}
	return payload.Input
}

// isContinuation reports whether item is a user message whose only text is
// converters.ContinuationPrompt.
func isContinuation(t *testing.T, item string) bool {
	t.Helper()
	var msg struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal([]byte(item), &msg); err != nil {
		t.Fatalf("json.Unmarshal(input item) err = %v\n%s", err, item)
	}
	if msg.Role != "user" {
		return false
	}
	var text string
	if err := json.Unmarshal(msg.Content, &text); err == nil {
		return text == converters.ContinuationPrompt
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(msg.Content, &parts); err != nil {
		t.Fatalf("json.Unmarshal(message content) err = %v\n%s", err, msg.Content)
	}
	return len(parts) == 1 && parts[0].Type == "input_text" && parts[0].Text == converters.ContinuationPrompt
}
