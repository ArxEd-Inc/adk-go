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

package openai

import (
	"google.golang.org/adk/v2/model/openai/internal/responses"
	"google.golang.org/adk/v2/model/openai/internal/shared"
)

// The sentinels are defined in the internal package the endpoint paths return
// them from, and aliased here. Assignment preserves identity, so errors.Is is
// unaffected.
var (
	// ErrModelNameRequired is returned when a model name is not provided.
	ErrModelNameRequired = shared.ErrModelNameRequired
	// ErrNoChoices is returned when a Chat Completions response carries no choices.
	ErrNoChoices = shared.ErrNoChoices
	// ErrRequestNil is returned when the provided request is nil.
	ErrRequestNil = shared.ErrRequestNil
	// ErrNoContents is returned when the LLM request has no contents.
	ErrNoContents = shared.ErrNoContents
	// ErrFunctionCallMissingName is returned when a function call is missing a name.
	ErrFunctionCallMissingName = shared.ErrFunctionCallMissingName
	// ErrTopKNotSupported is returned when TopK is used, which is not supported.
	ErrTopKNotSupported = shared.ErrTopKNotSupported
	// ErrStopSequencesNotSupported is returned when stop sequences are used with the Responses API, which does not support them.
	ErrStopSequencesNotSupported = shared.ErrStopSequencesNotSupported
	// ErrMultipleCandidatesNotSupported is returned when multiple candidates are requested, which is not supported.
	ErrMultipleCandidatesNotSupported = shared.ErrMultipleCandidatesNotSupported
	// ErrPenaltiesNotSupported is returned when frequency/presence penalties are used with the Responses API, which does not support them.
	ErrPenaltiesNotSupported = shared.ErrPenaltiesNotSupported
	// ErrLabelsNotSupported is returned when the request carries a label other than
	// the ADK agent-name label (adk_agent_name), which is ignored, or an empty
	// non-nil labels map. The Responses API has no request labels.
	ErrLabelsNotSupported = shared.ErrLabelsNotSupported
	// ErrSafetySettingsNotSupported is returned when Gemini safety settings are used, which is not supported.
	ErrSafetySettingsNotSupported = shared.ErrSafetySettingsNotSupported
	// ErrUnsupportedMIMEType is returned when an unsupported MIME type is used.
	ErrUnsupportedMIMEType = shared.ErrUnsupportedMIMEType
	// ErrMediaMIMETypeRequired is returned when a part carries media without a MIME type.
	ErrMediaMIMETypeRequired = shared.ErrMediaMIMETypeRequired
	// ErrMediaDataRequired is returned when a part carries inline media with no bytes.
	ErrMediaDataRequired = shared.ErrMediaDataRequired
	// ErrMediaURIRequired is returned when a part carries file data without a URI.
	ErrMediaURIRequired = shared.ErrMediaURIRequired
	// ErrMediaOnAssistantTurn is returned when a replayed assistant turn carries media.
	ErrMediaOnAssistantTurn = shared.ErrMediaOnAssistantTurn
	// ErrUnsupportedConfigField is returned when a generation config field has no equivalent on the selected API; the message names it.
	ErrUnsupportedConfigField = shared.ErrUnsupportedConfigField
	// ErrRequestConversion wraps every failure to convert a request into the
	// Responses API's format, each raised before any API call. Conversion is
	// deterministic, so a caller retrying failed calls should treat an error
	// wrapping it as permanent. The sentinels above that describe a request
	// still match the errors it wraps.
	ErrRequestConversion = shared.ErrRequestConversion
	// ErrRequestTooLarge is returned, before the request is sent, when it
	// would carry more inline media than FilesConfig.MaxInlineBytes allows.
	// IsRequestTooLargeError reports it.
	ErrRequestTooLarge = shared.ErrRequestTooLarge
	// ErrEmptyJSONSchema is returned when an empty JSON schema is provided.
	ErrEmptyJSONSchema = shared.ErrEmptyJSONSchema
	// ErrEmptyResponse is returned when the OpenAI API returns an empty response.
	ErrEmptyResponse = shared.ErrEmptyResponse
	// ErrNoOutputItems is returned when the response contains no output items.
	ErrNoOutputItems = shared.ErrNoOutputItems
	// ErrUnsupportedMessageContentType is returned when an unsupported message content type is used.
	ErrUnsupportedMessageContentType = shared.ErrUnsupportedMessageContentType
	// ErrFunctionCallArgs is returned when a function call's arguments are not a decodable JSON object.
	ErrFunctionCallArgs = shared.ErrFunctionCallArgs
	// ErrNoTextOrToolContent is returned when the response output does not contain text or tool content.
	ErrNoTextOrToolContent = shared.ErrNoTextOrToolContent
	// ErrResponseFailed is returned when the server reports the response itself
	// as failed, whatever output it came with. Such a failure arrives as HTTP
	// 200, and both a blocking call and a stream report it in place of the
	// output that would otherwise have read as a turn.
	ErrResponseFailed = shared.ErrResponseFailed
	// ErrStreamClosedEarly is returned when a stream ends without an error
	// before its terminal event ("response.completed" or
	// "response.incomplete"), in place of the turn it would have closed: a
	// streaming caller has the partial responses that arrived, and no final
	// one. The error names how many events arrived and the type of the last.
	ErrStreamClosedEarly = shared.ErrStreamClosedEarly
	// ErrStreamIdle is returned when a stream delivers no event within
	// Config.StreamIdleTimeout and is canceled for it, rather than the
	// context error the cancellation leaves behind. The error names how many
	// events arrived and the type of the last.
	ErrStreamIdle = shared.ErrStreamIdle
)

// ServerError is a failure the server reported after answering HTTP 200: an
// error event in a stream, or a response whose own status is failed. Its Code
// is the server's error code, such as "rate_limit_exceeded" or
// "server_error", for a caller deciding whether to retry. A failed response's
// ServerError also matches ErrResponseFailed with errors.Is.
type ServerError = shared.ServerError

// SkippedOutputItemTypesKey is the CustomMetadata key under which a turn lists
// the types of the output items it left out, having no part for them.
const SkippedOutputItemTypesKey = responses.SkippedOutputItemTypesKey
