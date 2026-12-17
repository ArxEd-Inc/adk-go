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

package converters

import (
	"encoding/base64"
	"slices"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"google.golang.org/genai"
)

// thinkingPart is a signed thought, which converts to a thinking block.
func thinkingPart(signature string) *genai.Part {
	return &genai.Part{Thought: true, Text: "weighing the routes", ThoughtSignature: []byte(signature)}
}

// blockSummary names each block of an assistant message: "thinking:<signature>",
// "redacted:<data>", "text:<text>" or "tool_use:<name>".
func blockSummary(t *testing.T, blocks []anthropic.ContentBlockParamUnion) []string {
	t.Helper()
	var summary []string
	for _, block := range blocks {
		switch {
		case block.OfThinking != nil:
			signature, err := base64.StdEncoding.DecodeString(block.OfThinking.Signature)
			if err != nil {
				t.Fatalf("thinking signature %q is not base64: %v", block.OfThinking.Signature, err)
			}
			summary = append(summary, "thinking:"+string(signature))
		case block.OfRedactedThinking != nil:
			summary = append(summary, "redacted:"+block.OfRedactedThinking.Data)
		case block.OfText != nil:
			summary = append(summary, "text:"+block.OfText.Text)
		case block.OfToolUse != nil:
			summary = append(summary, "tool_use:"+block.OfToolUse.Name)
		default:
			summary = append(summary, "other")
		}
	}
	return summary
}

// TestContentsToMessagesWithMarkedBlocks_MergedAssistantTurnsKeepOneTurnsThinking
// pins what a merge of adjacent model turns sends: Claude rejects an assistant
// message holding thinking from more than one response, so the merged message
// keeps the thinking of the latest turn that brought any, ahead of its other
// blocks.
func TestContentsToMessagesWithMarkedBlocks_MergedAssistantTurnsKeepOneTurnsThinking(t *testing.T) {
	question := genai.NewContentFromText("Which ferry reaches the island first?", "user")
	call := &genai.Part{FunctionCall: &genai.FunctionCall{ID: "call_1", Name: "timetable"}}
	tests := []struct {
		name  string
		turns []*genai.Content
		want  []string
	}{
		{
			name: "two thinking turns keep the newer one's",
			turns: []*genai.Content{
				{Role: "model", Parts: []*genai.Part{thinkingPart("sig-first"), {Text: "The north route"}}},
				{Role: "model", Parts: []*genai.Part{thinkingPart("sig-second"), {Text: "is faster."}}},
			},
			want: []string{"thinking:sig-second", "text:The north route", "text:is faster."},
		},
		{
			name: "earlier redacted thinking goes too",
			turns: []*genai.Content{
				{Role: "model", Parts: []*genai.Part{{Thought: true, ThoughtSignature: encodeRedactedThinking("sealed")}}},
				{Role: "model", Parts: []*genai.Part{thinkingPart("sig-second"), {Text: "The north route."}}},
			},
			want: []string{"thinking:sig-second", "text:The north route."},
		},
		{
			name: "a tool-only turn keeps the signed thinking before it",
			turns: []*genai.Content{
				{Role: "model", Parts: []*genai.Part{thinkingPart("sig-first"), {Text: "Checking the timetable."}}},
				{Role: "model", Parts: []*genai.Part{call}},
			},
			want: []string{"thinking:sig-first", "text:Checking the timetable.", "tool_use:timetable"},
		},
		{
			name: "a tool-only turn after two thinking turns keeps the newer thinking",
			turns: []*genai.Content{
				{Role: "model", Parts: []*genai.Part{thinkingPart("sig-first")}},
				{Role: "model", Parts: []*genai.Part{thinkingPart("sig-second")}},
				{Role: "model", Parts: []*genai.Part{call}},
			},
			want: []string{"thinking:sig-second", "tool_use:timetable"},
		},
		{
			name: "thinking after a turn without any goes first",
			turns: []*genai.Content{
				{Role: "model", Parts: []*genai.Part{{Text: "The north route"}}},
				{Role: "model", Parts: []*genai.Part{thinkingPart("sig-second"), {Text: "is faster."}}},
			},
			want: []string{"thinking:sig-second", "text:The north route", "text:is faster."},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			contents := append([]*genai.Content{question}, tt.turns...)
			messages, _, err := ContentsToMessagesWithMarkedBlocks(contents, ContentsOptions{})
			if err != nil {
				t.Fatalf("ContentsToMessagesWithMarkedBlocks: %v", err)
			}
			if len(messages) != 2 || messages[1].Role != anthropic.MessageParamRoleAssistant {
				t.Fatalf("messages = %+v, want the question and one merged assistant message", messages)
			}
			if got := blockSummary(t, messages[1].Content); !slices.Equal(got, tt.want) {
				t.Errorf("merged assistant blocks = %v, want %v", got, tt.want)
			}
		})
	}
}

// TestContentsToMessagesWithMarkedBlocks_OrdinalsFollowTheThinkingMerge pins
// the marked-block ordinals across a merge that drops thinking: blocks after a
// dropped one, in the merged message and in every later message, report their
// new positions, and a mark on a dropped block goes with it.
func TestContentsToMessagesWithMarkedBlocks_OrdinalsFollowTheThinkingMerge(t *testing.T) {
	t.Run("marks after a dropped block move with their blocks", func(t *testing.T) {
		contents := []*genai.Content{
			genai.NewContentFromText("Which ferry reaches the island first?", "user"),
			{Role: "model", Parts: []*genai.Part{thinkingPart("sig-first"), {Text: "The north route"}}},
			{Role: "model", Parts: []*genai.Part{thinkingPart("sig-second"), markedPart(&genai.Part{Text: "is faster."})}},
			{Role: "user", Parts: []*genai.Part{markedPart(&genai.Part{Text: "And on Sundays?"})}},
		}
		messages, ordinals, err := ContentsToMessagesWithMarkedBlocks(contents, ContentsOptions{})
		if err != nil {
			t.Fatalf("ContentsToMessagesWithMarkedBlocks: %v", err)
		}
		if len(messages) != 3 {
			t.Fatalf("messages = %+v, want three", messages)
		}
		// The question is ordinal 0; the merged message holds the newer
		// thinking, "The north route" and "is faster." at 1 to 3; the last
		// question is 4.
		if want := []int{3, 4}; !slices.Equal(ordinals, want) {
			t.Fatalf("marked block ordinals = %v, want %v", ordinals, want)
		}
		if text := messages[1].Content[2].OfText; text == nil || text.Text != "is faster." {
			t.Errorf("ordinal 3 names block %+v, want the marked answer", messages[1].Content[2])
		}
		if text := messages[2].Content[0].OfText; text == nil || text.Text != "And on Sundays?" {
			t.Errorf("ordinal 4 names block %+v, want the marked question", messages[2].Content[0])
		}
	})

	t.Run("a mark on a dropped block goes", func(t *testing.T) {
		contents := []*genai.Content{
			genai.NewContentFromText("Which ferry reaches the island first?", "user"),
			{Role: "model", Parts: []*genai.Part{markedPart(thinkingPart("sig-first"))}},
			{Role: "model", Parts: []*genai.Part{thinkingPart("sig-second"), {Text: "The north route."}}},
		}
		_, ordinals, err := ContentsToMessagesWithMarkedBlocks(contents, ContentsOptions{})
		if err != nil {
			t.Fatalf("ContentsToMessagesWithMarkedBlocks: %v", err)
		}
		if len(ordinals) != 0 {
			t.Errorf("marked block ordinals = %v, want none", ordinals)
		}
	})
}
