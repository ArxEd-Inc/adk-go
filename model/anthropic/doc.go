// Copyright 2025 Alcova AI
// Copyright 2026 Litix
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
//
// Modified by Litix from github.com/Alcova-AI/adk-anthropic-go (v0.1.18).

// Package anthropic implements the [model.LLM] interface for Anthropic Claude
// models via the direct Anthropic API or Google Cloud Vertex AI.
//
// It is vendored from github.com/Alcova-AI/adk-anthropic-go (v0.1.18, Apache
// 2.0) and adapted to the ADK's model/<provider> layout, then corrected for the
// latest Claude models and for Vertex AI: thinking is adaptive with a per-model
// effort for adaptive-capable models, or a budget_tokens form for models that
// reject adaptive thinking (selected per model via Config.ThinkingMode); tool-use
// IDs are sanitized to Anthropic's required shape; tool input schemas resolve a root
// $ref and alias over-long top-level property keys; a function's documented
// response schema, which the Messages API has no field for, is appended to its
// tool description; non-streaming requests are issued as streaming internally
// (Vertex rejects large non-streaming calls); a refusal (HTTP 200 with
// stop_reason "refusal", from the newer models' safety
// classifiers or the model itself) is surfaced as an error response carrying its
// stop_details rather than as a silent empty turn; and redacted thinking is round-tripped
// faithfully (its data rides in the thought signature), while a thought that
// cannot be replayed is an error rather than silently dropped. Tools may be
// declared with deferred loading (see [DeferredLoadingTool]), and a tool's result
// may make deferred tools callable through tool_reference blocks (see
// Config.ToolReferencesResponseKey), so a conversation can grow the set of tools
// the model sees without changing the tools array. Both the Vertex AI
// and direct Anthropic API backends are selectable via [Config] (Variant /
// ANTHROPIC_USE_VERTEX); both paths are exercised.
//
// TODO(#225): replace this package with upstream's model/anthropicmodel
// (google/adk-go#1866, experimental since v2.7.0) once it covers what this
// package adds: streaming for callers that don't ask for it (needed at large
// max_tokens), requests that set a thinking level, thought signatures in this
// package's encoding (sessions persisted through it replay them), caller-placed
// prompt-cache breakpoints with per-breakpoint TTLs, deferred tool loading with
// tool_reference results, Files API document references, input_examples,
// cache-write usage split by TTL, errors that wrap the SDK's *anthropic.Error,
// and a stream that closes before message_stop reported as an error.
// https://github.com/google/adk-go/issues/225
package anthropic
