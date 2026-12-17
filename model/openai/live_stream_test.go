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
	"os"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

// TestLiveStreamIdleBound streams one request that makes the model reason at
// EffortXHigh under a StreamIdleTimeout, and checks that a healthy stream from
// the real API still ends with its terminal event: a final response that
// closes the turn with a clean stop, and neither ErrStreamClosedEarly nor
// ErrStreamIdle. Fakes cannot show that the real server's terminal event is
// recognized. It runs only when both OPENAI_API_KEY and
// OPENAI_LIVE_TEST_MODEL are set, like TestLive.
func TestLiveStreamIdleBound(t *testing.T) {
	apiKey, modelName := os.Getenv("OPENAI_API_KEY"), os.Getenv("OPENAI_LIVE_TEST_MODEL")
	if apiKey == "" || modelName == "" {
		t.Skip("set OPENAI_API_KEY and OPENAI_LIVE_TEST_MODEL to run against the real API")
	}
	llm, err := NewModel(t.Context(), modelName, &Config{
		APIKey:            apiKey,
		Effort:            EffortXHigh,
		StreamIdleTimeout: 2 * time.Minute,
	})
	if err != nil {
		t.Fatalf("NewModel() err = %v", err)
	}
	req := &model.LLMRequest{Contents: []*genai.Content{genai.NewContentFromText(
		"An orchard packs apples into crates of 12 and pears into crates of 8. A truck holds 30 crates and "+
			"must carry exactly as many apples as pears, with at least one crate of each. What is the largest "+
			"number of apples it can carry? Answer with the number and one sentence of reasoning.",
		genai.RoleUser,
	)}}

	var final *model.LLMResponse
	var partials int
	for resp, err := range llm.GenerateContent(t.Context(), req, true) {
		if err != nil {
			t.Fatalf("GenerateContent() err = %v", err)
		}
		if resp.Partial {
			partials++
			continue
		}
		if final != nil {
			t.Fatalf("got a second final response %+v", resp)
		}
		final = resp
	}
	if final == nil {
		t.Fatal("stream ended without a final response")
	}
	if !final.TurnComplete || final.FinishReason != genai.FinishReasonStop {
		t.Errorf("final TurnComplete, FinishReason = %v, %q, want true, %q",
			final.TurnComplete, final.FinishReason, genai.FinishReasonStop)
	}
	if final.UsageMetadata == nil {
		t.Error("final UsageMetadata = nil, want the terminal event's usage")
	}
	t.Logf("%d partial responses, then %q", partials, answerText(final))
}
