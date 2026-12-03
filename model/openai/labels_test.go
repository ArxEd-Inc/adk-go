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

package openai

import (
	"encoding/json"
	"errors"
	"io"
	"maps"
	"net/http"
	"strings"
	"sync"
	"testing"

	"github.com/openai/openai-go/v3/option"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

// recordingServer answers every request with completedBody, re-served as the
// stream this package always asks for, and keeps each request body for the
// test to read once the call has returned.
type recordingServer struct {
	url    string
	client *http.Client

	mu     sync.Mutex
	bodies [][]byte
}

func newRecordingServer(t *testing.T) *recordingServer {
	t.Helper()
	s := &recordingServer{}
	server := newLoopbackServer(t, func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		s.mu.Lock()
		s.bodies = append(s.bodies, body)
		s.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, completedBody)
	})
	s.url, s.client = server.URL, server.Client()
	return s
}

func (s *recordingServer) requests() [][]byte {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.bodies
}

func (s *recordingServer) newModel(t *testing.T) model.LLM {
	t.Helper()
	llm, err := NewModel(t.Context(), "gpt-4o-mini", &Config{
		APIKey:     "test",
		BaseURL:    s.url + "/v1",
		HTTPClient: s.client,
		Options:    []option.RequestOption{blockingAsStream},
	})
	if err != nil {
		t.Fatalf("NewModel() err = %v", err)
	}
	return llm
}

// assertNoLabelsSent fails the test when a request body carries labels, which
// the Responses API does not have.
func assertNoLabelsSent(t *testing.T, body []byte) {
	t.Helper()
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil {
		t.Fatalf("json.Unmarshal(request body) err = %v", err)
	}
	for key := range payload {
		if strings.Contains(strings.ToLower(key), "label") {
			t.Errorf("request body carries %q = %v, want no labels", key, payload[key])
		}
	}
}

// TestAgentFlow_AcceptsTheAgentNameLabel runs an agent on this model through a
// runner. The agent flow labels every model request with the agent's name
// (model.AgentNameLabel), which the Responses API cannot carry, so the request
// has to go out without it rather than be refused.
func TestAgentFlow_AcceptsTheAgentNameLabel(t *testing.T) {
	ctx := t.Context()
	const appName, userID, sessionID = "harbor", "user", "session"
	server := newRecordingServer(t)

	tideReader, err := llmagent.New(llmagent.Config{
		Name:        "tideTableReader",
		Description: "reads a harbor's tide table",
		Instruction: "Answer briefly.",
		Model:       server.newModel(t),
	})
	if err != nil {
		t.Fatalf("llmagent.New() err = %v", err)
	}
	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(ctx, &session.CreateRequest{AppName: appName, UserID: userID, SessionID: sessionID}); err != nil {
		t.Fatalf("Create() err = %v", err)
	}
	r, err := runner.New(runner.Config{AppName: appName, Agent: tideReader, SessionService: sessionService})
	if err != nil {
		t.Fatalf("runner.New() err = %v", err)
	}

	var answer strings.Builder
	for ev, err := range r.Run(ctx, userID, sessionID, genai.NewContentFromText("When is high tide?", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() yielded err = %v, want the agent-name label accepted", err)
		}
		if ev == nil || ev.Content == nil || ev.Author != tideReader.Name() {
			continue
		}
		for _, part := range ev.Content.Parts {
			answer.WriteString(part.Text)
		}
	}

	bodies := server.requests()
	if len(bodies) != 1 {
		t.Fatalf("requests sent = %d, want 1", len(bodies))
	}
	assertNoLabelsSent(t, bodies[0])
	if got := answer.String(); got != "hi" {
		t.Errorf("agent answer = %q, want %q", got, "hi")
	}
}

// TestGenerateContent_RefusesEveryLabelButTheAgentName pins which labels a
// caller may set: the agent-name label alone is accepted and dropped, and any
// other label, or an empty labels map, is refused before a request leaves.
func TestGenerateContent_RefusesEveryLabelButTheAgentName(t *testing.T) {
	tests := []struct {
		name    string
		labels  map[string]string
		wantErr error
	}{
		{name: "no labels", labels: nil},
		{name: "agent name only", labels: map[string]string{model.AgentNameLabel: "tideTableReader"}},
		{name: "agent name and another", labels: map[string]string{model.AgentNameLabel: "tideTableReader", "harbor": "north"}, wantErr: ErrLabelsNotSupported},
		{name: "another only", labels: map[string]string{"harbor": "north"}, wantErr: ErrLabelsNotSupported},
		{name: "empty map", labels: map[string]string{}, wantErr: ErrLabelsNotSupported},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := newRecordingServer(t)
			req := &model.LLMRequest{
				Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
				Config:   &genai.GenerateContentConfig{Labels: tt.labels},
			}
			want := maps.Clone(tt.labels)
			var gotErr error
			for _, err := range server.newModel(t).GenerateContent(t.Context(), req, false) {
				if err != nil {
					gotErr = err
				}
			}
			bodies := server.requests()
			if tt.wantErr != nil {
				if !errors.Is(gotErr, tt.wantErr) {
					t.Errorf("GenerateContent() err = %v, want %v", gotErr, tt.wantErr)
				}
				if len(bodies) != 0 {
					t.Error("a request reached the server, want it refused before sending")
				}
				return
			}
			if gotErr != nil {
				t.Fatalf("GenerateContent() err = %v", gotErr)
			}
			if len(bodies) != 1 {
				t.Fatalf("requests sent = %d, want 1", len(bodies))
			}
			assertNoLabelsSent(t, bodies[0])
			if !maps.Equal(req.Config.Labels, want) {
				t.Errorf("request labels = %v after the call, want the caller's %v unchanged", req.Config.Labels, want)
			}
		})
	}
}
