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
	"errors"
	"fmt"
	"iter"
	"slices"
	"time"

	"github.com/openai/openai-go/v3"
	oairesponses "github.com/openai/openai-go/v3/responses"
	oaishared "github.com/openai/openai-go/v3/shared"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/llminternal/converters"
	"google.golang.org/adk/v2/model"

	"google.golang.org/adk/v2/model/openai/internal/shared"
)

// Model talks to the Responses API. It is what openai.NewModel returns.
type Model struct {
	client *openai.Client
	name   string
	opts   Options

	// files resolves inline documents to Files API references; nil sends them
	// inline.
	files *filesResolver
}

// Options carries the model-wide settings openai.Config translates into, each
// applied to every request the model sends.
type Options struct {
	// Effort, when set, is the reasoning effort of every request, in place of
	// the one a request's ThinkingConfig resolves to.
	Effort oaishared.ReasoningEffort

	// DefaultMaxTokens caps the output of a request that sets no
	// MaxOutputTokens of its own. Zero leaves such a request uncapped.
	DefaultMaxTokens int64

	// PromptCaching places explicit prompt cache breakpoints; nil places none.
	PromptCaching *shared.PromptCachingConfig

	// ToolReferencesResponseKey names the function-response key under which a
	// tool lists deferred tools to make callable, or "" for none.
	ToolReferencesResponseKey string

	// Files, when set, sends inline documents as Files API references; nil
	// sends every document inline.
	Files *shared.FilesConfig

	// FilesIdentity distinguishes the API key and base URL uploads are made
	// with, so models of different projects never share a file ID.
	FilesIdentity string

	// StreamIdleTimeout, when positive, cancels a stream that delivers no
	// event for that long, and ends it with an error wrapping
	// shared.ErrStreamIdle. Zero sets no bound.
	StreamIdleTimeout time.Duration
}

// Name returns the model name a request is sent with when it does not name
// one itself.
func (m *Model) Name() string { return m.name }

// Capabilities reports that the Responses API accepts a native output schema
// together with tools in one request.
func (m *Model) Capabilities() model.Capabilities {
	return model.Capabilities{AcceptsOutputSchemaAndTools: true}
}

// GenerateContent converts a generic LLMRequest into an OpenAI-specific request,
// then calls the OpenAI API.
//
// The request is streamed whether or not the caller streams. A blocking
// request holds one HTTP response open, silent, for as long as the model
// takes, which for a long output at a high reasoning effort runs past the
// idle timeouts of the proxies between caller and API; a stream keeps it
// alive. A caller that does not stream receives only the stream's final,
// aggregated response.
func (m *Model) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	if req == nil {
		return shared.SingleErrorSequence(shared.ErrRequestNil)
	}
	sent := withContinuation(req)
	return func(yield func(*model.LLMResponse, error) bool) {
		answered := false
		for attempt := 0; ; attempt++ {
			fileIDs, err := m.resolveFiles(ctx, req)
			if err != nil {
				yield(nil, err)
				return
			}
			params, err := buildParamsFor(m.name, req, m.opts, fileIDs)
			if err == nil && sent != req {
				// The request is converted as it came first, so one whose own
				// contents send nothing still fails rather than going out as
				// the continuation alone.
				params, err = buildParamsFor(m.name, sent, m.opts, fileIDs)
			}
			if err != nil {
				yield(nil, fmt.Errorf("%w: %w", shared.ErrRequestConversion, err))
				return
			}
			retry := false
			for resp, err := range m.generateStream(ctx, params, shared.RequestTimeout(req.Config)) {
				if err != nil && !answered && attempt == 0 && m.shouldReuploadFiles(err, fileIDs) {
					// Nothing reached the caller yet, so the attempt can be
					// made again with the files uploaded afresh.
					m.files.forget(fileIDs)
					retry = true
					break
				}
				if err == nil && resp.Partial && !stream {
					continue
				}
				answered = true
				if !yield(resp, err) {
					return
				}
			}
			if !retry {
				break
			}
		}
		if !answered && !stream {
			// A streaming caller has the partial responses to go on; this one
			// would be left with nothing and no reason, as when the server
			// answers without a single stream event.
			yield(nil, fmt.Errorf("%w: the stream ended without a response", shared.ErrEmptyResponse))
		}
	}
}

// withContinuation returns req when its contents are empty or end on a user
// turn, and otherwise a copy of req whose contents end with a user turn of
// converters.ContinuationPrompt, so that a history ending on the model's own
// turn still asks the model for more. The caller's request and its contents
// are left unchanged.
//
// The turn is decided on the last content's role, as ADK's contents processor
// decided it when it added this turn itself, before v2.10.0 moved it into the
// model packages. Upstream's openaimodel decides on the converted input
// instead, which sends no turn after a model turn whose only part is
// reasoning this package drops; this package keeps the turn there.
func withContinuation(req *model.LLMRequest) *model.LLMRequest {
	n := len(req.Contents)
	if n == 0 {
		return req
	}
	if last := req.Contents[n-1]; last == nil || last.Role == string(genai.RoleUser) {
		return req
	}
	continued := *req
	continued.Contents = append(slices.Clip(req.Contents), genai.NewContentFromText(converters.ContinuationPrompt, genai.RoleUser))
	return &continued
}

// resolveFiles returns the request's Files API references, or nil when the
// model sends documents inline.
func (m *Model) resolveFiles(ctx context.Context, req *model.LLMRequest) (map[*genai.Blob]string, error) {
	if m.files == nil {
		return nil, nil
	}
	return m.files.resolve(ctx, req)
}

// shouldReuploadFiles reports whether a failed attempt that referenced the
// given files should be made once more with fresh uploads: the API refused it
// as referring to a file it cannot find, which a file deleted before its
// expiry causes.
func (m *Model) shouldReuploadFiles(err error, fileIDs map[*genai.Blob]string) bool {
	return m.files != nil && len(fileIDs) > 0 && isMissingFileError(err)
}

func (m *Model) generateStream(ctx context.Context, params oairesponses.ResponseNewParams, timeout time.Duration) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		// Shadowed for the same reason as in generate: reassigning the captured
		// ctx would poison a second range with the first one's cancellation.
		ctx := ctx
		callerCtx := ctx
		// Bounds the whole stream rather than its first byte, the caller's time
		// in the range body included, so a slow consumer can exhaust its own
		// deadline while the provider keeps up.
		if timeout > 0 {
			var cancel context.CancelFunc
			ctx, cancel = context.WithTimeout(ctx, timeout)
			defer cancel()
		}
		// The idle bound, unlike the timeout above, counts only time spent
		// waiting on the server: armed before the request goes out, so the wait
		// for the response headers and the first event counts, and stopped
		// while the caller handles each response. A stream kept open by SSE
		// comments alone is still caught, since the decoder skips them inside
		// Next.
		var idleTimer *time.Timer
		if idle := m.opts.StreamIdleTimeout; idle > 0 {
			var cancel context.CancelCauseFunc
			ctx, cancel = context.WithCancelCause(ctx)
			defer cancel(nil)
			idleTimer = time.AfterFunc(idle, func() { cancel(shared.ErrStreamIdle) })
			defer idleTimer.Stop()
		}
		stream := m.client.Responses.NewStreaming(ctx, params)
		defer func() { _ = stream.Close() }()

		waitedBefore := false
		nextEvent := func() bool {
			if idleTimer == nil {
				return stream.Next()
			}
			if waitedBefore {
				idleTimer.Reset(m.opts.StreamIdleTimeout)
			}
			waitedBefore = true
			more := stream.Next()
			// A timer firing between Next returning and this Stop has already
			// canceled the stream, which then reads as idle: it was silent for
			// the whole bound.
			idleTimer.Stop()
			return more
		}

		aggregator := llminternal.NewStreamingResponseAggregator()
		translator := newStreamTranslator()

		var term terminalEvent
		// What a stream that ends badly reports of how far it got: whether
		// the server sent the event that ends every turn, whatever its payload
		// held, how many events it sent, and the type of the last.
		var terminalArrived bool
		var events int
		var lastEventType string

		for nextEvent() {
			event := stream.Current()
			events++
			lastEventType = event.Type
			if event.Type == responseCompleted || event.Type == responseIncomplete {
				terminalArrived = true
			}
			// First terminal object wins: a later one, or a stray
			// "response.created", would relabel a truncated turn a clean stop.
			// An event whose response never decoded is not one of those, hence
			// carriesResponse.
			if !term.seen {
				switch event.Type {
				case responseCreated:
					created := event.AsResponseCreated()
					if carriesResponse(&created.Response) {
						term.resp = &created.Response
					}
				case responseCompleted:
					completed := event.AsResponseCompleted()
					if carriesResponse(&completed.Response) {
						term.resp, term.seen = &completed.Response, true
					}
				case responseIncomplete:
					incomplete := event.AsResponseIncomplete()
					if carriesResponse(&incomplete.Response) {
						term.resp, term.seen, term.incomplete = &incomplete.Response, true, true
					}
				}
			}

			// First, we convert the OpenAI streaming event format to our generic genai.GenerateContentResponse format.
			genaiResp, err := translator.process(event)
			if err != nil {
				yield(nil, err)
				return
			}
			if genaiResp == nil {
				continue
			}
			// Then, we accumulate the streaming responses and yield them as discrete LLMResponses.
			for resp, err := range aggregator.ProcessResponse(ctx, genaiResp) {
				if err == nil && term.resp != nil {
					attachMetadata(resp, term.resp)
				}
				if !yield(resp, err) {
					return
				}
			}
		}
		if err := stream.Err(); err != nil {
			if errors.Is(context.Cause(ctx), shared.ErrStreamIdle) && callerCtx.Err() == nil {
				// The stream's own context error would read as the caller's
				// cancellation to a caller that checks for one.
				yield(nil, fmt.Errorf("%w (%s)", shared.ErrStreamIdle, streamProgress(events, lastEventType)))
				return
			}
			yield(nil, err)
			return
		}
		// A failure stated in the terminal event's body rather than as a
		// "response.failed" event, which nothing before this point tells from a
		// healthy stream. Checked after the loop so a terminal event still
		// overrides a "response.created" that announced a failure, and deltas
		// already yielded stay yielded.
		if term.resp != nil && reportsFailure(term.resp) {
			yield(nil, failedResponseError(term.resp))
			return
		}
		if !terminalArrived {
			// The connection closed cleanly before the server said the turn
			// ended, which openai-go reports as the end of the stream. What
			// streamed is a turn cut off, not a finished one, and nothing
			// streamed at all is no turn: either way the call failed, and a
			// caller retrying failed calls should see it. Deltas already
			// yielded stay yielded.
			yield(nil, fmt.Errorf("%w (%s)", shared.ErrStreamClosedEarly, streamProgress(events, lastEventType)))
			return
		}

		final := aggregator.Close()
		var completedContent *genai.Content
		var terminalConversionErr error
		if !shared.CarriesContent(final) && term.seen {
			// The deltas contributed nothing that survived aggregation, but the
			// terminal event can still hold the whole turn: a batched message,
			// or a tool call the aggregator dropped. Rebuild it the way the
			// blocking path would, so the two agree on such a stream.
			genaiResp, err := convertResponse(term.resp)
			switch {
			case err == nil:
				final = converters.Genai2LLMResponse(genaiResp)
			case final != nil && shared.IsEmptyOutput(err):
				// Nothing to rebuild from, but the aggregator did produce a
				// turn: report it with the reason the event carries rather than
				// failing a call the model answered. A truncated turn is
				// exactly the shape that arrives with no output.
			case final == nil && shared.IsEmptyOutput(err) &&
				finishReason(term.resp, term.incomplete) == genai.FinishReasonMaxTokens:
				// The output cap ended the turn before it produced anything.
				// That is a turn cut short, reported as one, MAX_TOKENS,
				// rather than as an error a caller would read as a failure to
				// retry: the same request meets the same cap. The error fields
				// name it too, since a turn with nothing to read is otherwise
				// dropped by the ADK's flow before a caller sees why it ended.
				final = &model.LLMResponse{
					Content:      &genai.Content{Role: string(genai.RoleModel)},
					ErrorCode:    string(genai.FinishReasonMaxTokens),
					ErrorMessage: "the output cap ended the turn before any output",
				}
			default:
				// Blocking fails the call on unusable output; match it rather
				// than pass an empty turn off as a successful one.
				yield(nil, err)
				return
			}
		} else if term.completed() {
			// A completed response can contain text that never arrived as a
			// delta. Use its content for the final response without re-emitting
			// it as a delta. Keep the aggregate if the snapshot is unusable or
			// omits content that was already streamed.
			if genaiResp, err := convertResponse(term.resp); err == nil {
				completedContent = genaiResp.Candidates[0].Content
				// If the snapshot preserves the streamed content, use it before
				// adoption so additional calls do not borrow streamed arguments.
				if shared.CompletedContentSupersedes(final.Content, completedContent) {
					final.Content = completedContent
				}
			} else {
				terminalConversionErr = err
			}
		}
		if final == nil {
			// No aggregated turn and nothing to rebuild one from.
			return
		}
		if err := adoptTerminalCalls(final, term); err != nil {
			yield(nil, err)
			return
		}
		// Retry after adoption: when the snapshot restates the call's ID and
		// arguments, correcting an item-ID fallback can make it supersede.
		if shared.CompletedContentSupersedes(final.Content, completedContent) {
			final.Content = completedContent
		}
		// Record only recovered failures; errors returned above belong to the
		// caller. Classify them without retaining provider-controlled error text.
		var errorType string
		switch {
		case errors.Is(terminalConversionErr, shared.ErrUnsupportedMessageContentType):
			errorType = "unsupported_message_content"
		case errors.Is(terminalConversionErr, shared.ErrFunctionCallArgs):
			errorType = "invalid_function_call_arguments"
		}
		if errorType != "" {
			trace.SpanFromContext(ctx).AddEvent("openai.terminal_response_conversion_failed",
				trace.WithAttributes(attribute.String("error.type", errorType)))
		}
		finalizeStreamResponse(final, term)
		if term.seen {
			attachCacheWrites(final, term.resp.Usage, cacheWriteTTL(params))
			if skipped := skippedOutputItemTypes(term.resp.Output); len(skipped) > 0 {
				if final.CustomMetadata == nil {
					final.CustomMetadata = map[string]any{}
				}
				final.CustomMetadata[SkippedOutputItemTypesKey] = skipped
				trace.SpanFromContext(ctx).AddEvent("openai.output_items_skipped",
					trace.WithAttributes(attribute.StringSlice("openai.output_item_types", skipped)))
			}
		}
		yield(final, nil)
	}
}

// streamProgress describes how far a stream got before it ended badly, for the
// error that reports it: the number of events it delivered and the type of the
// last.
func streamProgress(events int, lastEventType string) string {
	switch events {
	case 0:
		return "no events"
	case 1:
		return fmt.Sprintf("1 event, %q", lastEventType)
	}
	return fmt.Sprintf("%d events, last %q", events, lastEventType)
}

// terminalEvent is what the stream's terminal event said, as distinct from what
// the response it carried repeated: a "response.incomplete" declares a turn cut
// short even when its payload reports no status and no reason.
type terminalEvent struct {
	resp *oairesponses.Response
	// seen is set by a terminal event, the only kind that says why the turn
	// ended. It implies resp != nil.
	seen       bool
	incomplete bool
}

// completed reports whether the turn ended on a "response.completed", the only
// terminal event that states the turn's whole output. An incomplete one states
// as much of it as the model got to, so its payload cannot stand in for what
// streamed.
func (t terminalEvent) completed() bool {
	return t.seen && !t.incomplete
}

// carriesResponse reports whether an event delivered the response object the
// schema marks required. AsResponse* discards its unmarshal error and Response
// is a value field, so an omitted or empty object hands back a zero value that
// would otherwise outrank a well-formed event later in the turn. Any field
// having decoded stands for the object's presence; testing "id" alone would
// also reject a populated response that merely omits it. A bare "{}" leaves
// every raw value empty and is still rejected.
func carriesResponse(resp *oairesponses.Response) bool {
	j := &resp.JSON
	return j.ID.Valid() || j.Status.Valid() || j.Output.Valid() ||
		j.IncompleteDetails.Valid() || j.Error.Valid() || j.Model.Valid()
}

// adoptTerminalCalls makes the terminal event's tool calls the turn's own. Text
// has a partial form to prefer; a call does not, and the event states it the
// way blocking does — with the provider's call ID, and including any the
// aggregator dropped.
//
// They replace what streamed rather than merging with it. No key can reconcile
// the two lists: the streamed ID falls back to the item ID when
// "response.output_item.added" carries no "call_id", and a provider omitting it
// there may omit "id" on the terminal item too, so merging dispatches one call
// twice. Only the calls are the event's — they keep the position the turn's own
// calls held, so streaming and blocking agree on the shape of one response.
func adoptTerminalCalls(final *model.LLMResponse, term terminalEvent) error {
	if !term.seen {
		return nil
	}
	var items []oairesponses.ResponseOutputItemUnion
	for _, item := range term.resp.Output {
		if item.Type == "function_call" {
			items = append(items, item)
		}
	}
	if len(items) == 0 {
		// Naming no calls says nothing about them: what streamed stands.
		return nil
	}
	kept, streamedCalls, at := shared.PartsWithoutCalls(final.Content)
	if term.incomplete && len(items) < len(streamedCalls) {
		// Only a completed response states the turn's whole output. A shorter
		// list on an incomplete one is the truncation showing, so replacing
		// would discard a call the model made.
		return nil
	}
	// Paired before anything is replaced, so an unstated field is restored the
	// same way whichever branch below reports the call.
	paired := len(items) == len(streamedCalls)
	stated := make([]*genai.Part, 0, len(items))
	// Seeded with every ID the event states, so lending one cannot collide with
	// an ID a later item claims for itself.
	lent := make(map[string]bool, len(items))
	for _, item := range items {
		if item.CallID != "" {
			lent[item.CallID] = true
		}
	}
	restored := make(map[*genai.FunctionCall]bool, len(streamedCalls))
	for nth, item := range items {
		streamed := streamedCounterpart(item, nth, streamedCalls, paired)
		part, err := convertFunctionCall(item)
		if err != nil {
			if streamed == nil {
				// Nothing else states this call, so it is as unusable here as
				// it is to blocking, which rejects the same body.
				return err
			}
			// Arguments stated but unparseable lose the same thing arguments
			// left unstated lose, and the deltas built this call usably: the
			// two are one failure and take the fallback below, rather than
			// failing a turn the model answered.
			part = &genai.Part{FunctionCall: &genai.FunctionCall{Name: item.Name, ID: item.CallID}}
		}
		if restored[streamed] {
			// A streamed call restores onto one call: which of two items
			// naming one tool the model wrote the arguments for is unknowable,
			// and handing them to both dispatches the tool twice on input
			// meant once.
			streamed = nil
		}
		idFree := streamed != nil && streamed.ID != "" && !lent[streamed.ID]
		restoreUnstated(part, streamed, err == nil && item.JSON.Arguments.Valid(), idFree)
		if streamed != nil {
			restored[streamed] = true
			if idFree && part.FunctionCall.ID == streamed.ID {
				lent[streamed.ID] = true
			}
		}
		stated = append(stated, part)
	}
	if paired {
		// One slot per stated call: the nth call the turn reported takes the
		// nth the event states. Filling in place keeps a turn that interleaved
		// calls with text interleaved the same way.
		nth := 0
		for i, part := range final.Content.Parts {
			if part.FunctionCall == nil {
				continue
			}
			final.Content.Parts[i] = stated[nth]
			nth++
		}
		return nil
	}
	if final.Content == nil {
		final.Content = &genai.Content{Role: string(genai.RoleModel)}
	}
	if len(streamedCalls) == 0 && eventLeadsWithCall(term.resp.Output) {
		// No call survived aggregation, so there is no streamed position to
		// keep and the event's own ordering is the only one either path has.
		at = 0
	}
	parts := make([]*genai.Part, 0, len(kept)+len(stated))
	parts = append(parts, kept[:at]...)
	parts = append(parts, stated...)
	final.Content.Parts = append(parts, kept[at:]...)
	return nil
}

// streamedCounterpart finds the call the deltas built for the same tool intent
// the terminal item states, or nil when the two lists cannot be paired.
//
// What identifies the call is tried before where it sits, because
// [restoreUnstated] fills arguments from whatever this returns and a wrong
// pairing does so silently:
//
//  1. The call ID, the only identity both lists share, and the only pairing
//     left once the counts differ.
//  2. The tool's name, when exactly one streamed call bears it — the key for
//     an item whose missing call ID leaves the first one unusable.
//  3. Position, wrong on its own for an event listing the same calls in
//     another order.
//
// [namesAgree] gates every tier, so arguments never cross from one tool to
// another. Two calls to one tool, reordered and identified by neither, stay out
// of reach: nothing tells them apart.
func streamedCounterpart(item oairesponses.ResponseOutputItemUnion, nth int, streamed []*genai.FunctionCall, paired bool) *genai.FunctionCall {
	if item.CallID != "" {
		for _, call := range streamed {
			if call.ID == item.CallID && namesAgree(item, call) {
				return call
			}
		}
	}
	if item.Name != "" {
		var named *genai.FunctionCall
		for _, call := range streamed {
			if call.Name != item.Name {
				continue
			}
			if named != nil {
				// The name narrows to both, so it identifies neither.
				named = nil
				break
			}
			named = call
		}
		if named != nil {
			return named
		}
	}
	if paired && nth < len(streamed) && namesAgree(item, streamed[nth]) {
		return streamed[nth]
	}
	return nil
}

// namesAgree reports whether a terminal item and a streamed call name the same
// tool, counting a name either side leaves out as no disagreement.
func namesAgree(item oairesponses.ResponseOutputItemUnion, call *genai.FunctionCall) bool {
	return item.Name == "" || call.Name == "" || call.Name == item.Name
}

// eventLeadsWithCall reports whether the terminal event states a function call
// ahead of anything else it would turn into a part. Which text part a call
// belongs before cannot be read off the event, since the deltas concatenate
// into parts of their own; whether it comes first can.
func eventLeadsWithCall(items []oairesponses.ResponseOutputItemUnion) bool {
	for _, item := range items {
		switch item.Type {
		case "function_call":
			return true
		case "message", "reasoning":
			return false
		}
	}
	return false
}

// restoreUnstated keeps what streamed for the fields the terminal item left
// unstated. The event is authoritative for which calls a turn made, not for
// every field of each: an item naming a call but carrying no arguments says
// nothing about them, and taking the blank would dispatch the tool with no
// arguments and no error.
//
// Only an omitted field is restored — an "arguments" of "{}" is a call that
// takes none, and an empty string is the provider saying so poorly. streamed is
// the call this item restates, as [streamedCounterpart] pairs them, and is nil
// when the lists offer no way to say which that is: restoring from the wrong
// one would report arguments the model passed to a different tool.
//
// argsUsable is false for an item that stated no arguments and for one whose
// arguments no caller can read, which lose the same thing; idFree is false once
// another call has taken this ID.
func restoreUnstated(part *genai.Part, streamed *genai.FunctionCall, argsUsable, idFree bool) {
	call := part.FunctionCall
	if call == nil || streamed == nil {
		return
	}
	if !argsUsable && len(streamed.Args) > 0 {
		// Handed over rather than copied: the caller in adoptTerminalCalls
		// restores each streamed call onto one call only, so no two calls
		// reach a consumer sharing this map.
		call.Args = streamed.Args
	}
	if call.Name == "" {
		call.Name = streamed.Name
	}
	if call.ID == "" && idFree {
		// An item stating no call ID leaves the caller nothing to match the
		// tool's result back to, and what streamed is the ID the turn already
		// reported. It is lent once, because two calls under one ID cannot
		// both be answered.
		call.ID = streamed.ID
	}
}

// finalizeStreamResponse closes out a streamed turn on the aggregated response.
//
// Deltas carry no finish reason (see shared.SinglePartResponse), so this is the one
// response that marks the turn complete, and the last point where the terminal
// OpenAI response is in reach — hence the fields copied here, which are what
// let a streamed turn report what the same turn reports unstreamed. An erroring
// stream never arrives: the error ends the turn in place of TurnComplete.
func finalizeStreamResponse(final *model.LLMResponse, term terminalEvent) {
	final.TurnComplete = true
	signThoughts(final.Content)
	if term.resp != nil {
		attachMetadata(final, term.resp)
		final.ModelVersion = term.resp.Model
	}
	if !term.seen {
		// A terminal event arrived but its response did not decode (a stream
		// with no terminal event fails before this point), so the model never
		// said why it stopped, and finishReason would read that silence as a
		// clean stop. Usage is left alone for the same reason: at most
		// "response.created" is in hand and its counts are zero, which would
		// report a turn that did real work as having cost nothing.
		final.FinishReason = genai.FinishReasonUnspecified
		return
	}
	// term.seen implies term.resp != nil.
	final.UsageMetadata = convertUsage(term.resp.Usage)
	final.FinishReason = finishReason(term.resp, term.incomplete)
	final.LogprobsResult = logprobsFor(term.resp, shared.AnswerText(final.Content))
	attachFinishSignal(final, term.resp, term.incomplete)
	attachRefusal(final, term.resp)
}

// attachRefusal marks a turn in which the model refused as a safety stop,
// with the refusal as its error, as model/anthropic marks Claude's refusals
// and model/gemini a blocked prompt. The refusal stays in the content, where
// it streamed: the error fields are what make a caller treat the turn as
// declined rather than as an answer that happens to say no.
func attachRefusal(resp *model.LLMResponse, openaiResp *oairesponses.Response) {
	refusal := refusalText(openaiResp.Output)
	if refusal == "" {
		return
	}
	resp.FinishReason = genai.FinishReasonSafety
	resp.ErrorCode = string(genai.FinishReasonSafety)
	resp.ErrorMessage = "OpenAI refused the request: " + shared.ClipServerText(refusal)
}

// SkippedOutputItemTypesKey is the CustomMetadata key under which a turn lists
// the types of the output items it left out, having no part for them.
const SkippedOutputItemTypesKey = "openai_skipped_output_item_types"

// FinishMessageKey is the CustomMetadata key a turn that ended badly reports
// the provider's own account of why under; openai.FinishMessageKey, which
// must equal it, documents it for callers.
const FinishMessageKey = "openai_finish_message"

// attachFinishSignal surfaces why a turn did not end cleanly, in the place that
// suits what the turn produced.
//
// ErrorCode is not advisory: tool/agenttool fails the tool call on a non-empty
// one and discards the content, server/adka2a marks the A2A task failed, and
// model/gemini leaves it empty for any candidate carrying content. A turn with
// content therefore reports the provider's wording as metadata beside a
// FinishReason that already says it was cut short; only a turn with nothing to
// read uses the error fields. genai's PromptFeedback suits neither branch: the
// framework converter reads it only for a response with no candidates, and
// convertResponse always emits one.
func attachFinishSignal(resp *model.LLMResponse, openaiResp *oairesponses.Response, incompleteEvent bool) {
	if resp == nil || openaiResp == nil {
		return
	}
	switch resp.FinishReason {
	case genai.FinishReasonSafety, genai.FinishReasonOther:
	default:
		// MAX_TOKENS and STOP say all there is to say by themselves.
		return
	}
	msg := finishMessage(openaiResp, incompleteEvent)
	if shared.CarriesContent(resp) {
		if msg != "" {
			if resp.CustomMetadata == nil {
				resp.CustomMetadata = map[string]any{}
			}
			resp.CustomMetadata[FinishMessageKey] = msg
		}
		return
	}
	if resp.FinishReason == genai.FinishReasonSafety {
		// The same code model/gemini reports for a blocked prompt, so a caller
		// gating on it works across both.
		resp.ErrorCode = string(genai.BlockedReasonSafety)
	} else {
		resp.ErrorCode = string(genai.FinishReasonOther)
	}
	resp.ErrorMessage = msg
}

func attachMetadata(resp *model.LLMResponse, openaiResp *oairesponses.Response) {
	if resp == nil || openaiResp == nil {
		return
	}
	if resp.CustomMetadata == nil {
		resp.CustomMetadata = map[string]any{}
	}
	resp.CustomMetadata["openai_response_id"] = openaiResp.ID
	resp.CustomMetadata["openai_model"] = openaiResp.Model
}

// New returns a Model talking to the Responses API as modelName, applying
// opts to every request, or an error when opts.Files is invalid.
func New(client *openai.Client, modelName string, opts Options) (*Model, error) {
	m := &Model{client: client, name: modelName, opts: opts}
	if opts.Files != nil {
		files, err := newFilesResolver(*opts.Files, client, opts.FilesIdentity)
		if err != nil {
			return nil, err
		}
		m.files = files
	}
	return m, nil
}
