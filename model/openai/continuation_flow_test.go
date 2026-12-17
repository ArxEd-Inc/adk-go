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
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/llminternal/converters"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

// TestAgentFlow_ContinuesAHistoryEndingOnTheAgentsTurn resumes an agent on
// this model, through a runner and with no new message, in a session whose
// history ends on the agent's own answer. Since v2.10.0 ADK's flow leaves such
// a request ending on that answer and each model package adds the user turn
// that asks for more, so the request that reaches the API has to end on
// converters.ContinuationPrompt.
func TestAgentFlow_ContinuesAHistoryEndingOnTheAgentsTurn(t *testing.T) {
	ctx := t.Context()
	const appName, userID, sessionID = "harbor", "user", "session"
	server := newRecordingServer(t)

	ferryClerk, err := llmagent.New(llmagent.Config{
		Name:        "ferryClerk",
		Description: "answers questions about a harbor's ferries",
		Instruction: "Answer briefly.",
		Model:       server.newModel(t),
	})
	if err != nil {
		t.Fatalf("llmagent.New() err = %v", err)
	}
	sessionService := session.InMemoryService()
	created, err := sessionService.Create(ctx, &session.CreateRequest{AppName: appName, UserID: userID, SessionID: sessionID})
	if err != nil {
		t.Fatalf("Create() err = %v", err)
	}
	for _, turn := range []struct {
		author  string
		content *genai.Content
	}{
		{author: "user", content: genai.NewContentFromText("When does the ferry leave?", genai.RoleUser)},
		{author: ferryClerk.Name(), content: genai.NewContentFromText("At nine.", genai.RoleModel)},
	} {
		ev := session.NewEvent(ctx, "earlier-invocation")
		ev.Author, ev.Content = turn.author, turn.content
		if err := sessionService.AppendEvent(ctx, created.Session, ev); err != nil {
			t.Fatalf("AppendEvent() err = %v", err)
		}
	}
	r, err := runner.New(runner.Config{AppName: appName, Agent: ferryClerk, SessionService: sessionService})
	if err != nil {
		t.Fatalf("runner.New() err = %v", err)
	}

	for _, err := range r.Run(ctx, userID, sessionID, nil, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() yielded err = %v", err)
		}
	}

	bodies := server.requests()
	if len(bodies) != 1 {
		t.Fatalf("requests sent = %d, want 1", len(bodies))
	}
	var payload struct {
		Input []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"input"`
	}
	if err := json.Unmarshal(bodies[0], &payload); err != nil {
		t.Fatalf("json.Unmarshal(request body) err = %v", err)
	}
	if len(payload.Input) == 0 {
		t.Fatalf("request carried no input items:\n%s", bodies[0])
	}
	last := payload.Input[len(payload.Input)-1]
	if last.Role != "user" || !strings.Contains(string(last.Content), converters.ContinuationPrompt) {
		t.Errorf("last input item = role %q, content %s; want a user message of the continuation prompt", last.Role, last.Content)
	}
	if !strings.Contains(string(bodies[0]), "At nine.") {
		t.Errorf("request body is missing the agent's earlier answer:\n%s", bodies[0])
	}
}
