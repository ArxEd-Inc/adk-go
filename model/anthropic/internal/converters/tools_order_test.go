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
	"bytes"
	"encoding/json"
	"slices"
	"testing"

	"google.golang.org/genai"
)

// shelvingDeclaration declares a tool whose parameter schema carries four root keywords besides
// type, properties and required, the case in which the SDK alone would write them in map order.
func shelvingDeclaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{
		Name: "shelveBook",
		ParametersJsonSchema: map[string]any{
			"$schema":              "http://json-schema.org/draft-07/schema#",
			"title":                "Shelve a book",
			"type":                 "object",
			"additionalProperties": false,
			"properties": map[string]any{
				"isbn":  map[string]any{"type": "string"},
				"shelf": map[string]any{"$ref": "#/$defs/shelf"},
			},
			"required": []any{"isbn"},
			"$defs": map[string]any{
				"shelf": map[string]any{"type": "object", "properties": map[string]any{
					"aisle": map[string]any{"type": "integer"},
					"row":   map[string]any{"type": "integer"},
				}},
			},
		},
	}
}

// topLevelKeys returns the keys of the JSON object in data in the order they are written.
func topLevelKeys(t *testing.T, data []byte) []string {
	t.Helper()
	dec := json.NewDecoder(bytes.NewReader(data))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		t.Fatalf("input_schema %s does not open an object: %v", data, err)
	}
	var keys []string
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			t.Fatalf("reading a key of %s: %v", data, err)
		}
		keys = append(keys, tok.(string))
		var skip json.RawMessage
		if err := dec.Decode(&skip); err != nil {
			t.Fatalf("reading the value of %q in %s: %v", keys[len(keys)-1], data, err)
		}
	}
	return keys
}

// TestFunctionDeclarationToToolWritesExtraKeywordsInSortedOrder verifies that a schema with two or
// more root keywords besides type, properties and required serializes to the same bytes on every
// conversion, with the SDK's own fields first and the other keywords after them in sorted order.
// Tool definitions open the cached prompt prefix, so any change between identical requests misses
// the cache.
func TestFunctionDeclarationToToolWritesExtraKeywordsInSortedOrder(t *testing.T) {
	var first []byte
	for i := range 20 {
		tool := FunctionDeclarationToTool(shelvingDeclaration(), map[string]string{})
		got, err := json.Marshal(tool.OfTool.InputSchema)
		if err != nil {
			t.Fatalf("json.Marshal(input_schema): %v", err)
		}
		if i == 0 {
			first = got
			continue
		}
		if !bytes.Equal(got, first) {
			t.Fatalf("conversion %d wrote\n%s\nwant the first conversion's\n%s", i, got, first)
		}
	}

	keys := topLevelKeys(t, first)
	want := []string{"properties", "required", "type", "$defs", "$schema", "additionalProperties", "title"}
	sdkFields, extras := keys[:3], keys[3:]
	slices.Sort(sdkFields)
	if !slices.Equal(append(slices.Clone(sdkFields), extras...), want) {
		t.Errorf("input_schema keys = %v, want the SDK's properties, required and type first, then %v", keys, want[3:])
	}

	var schema map[string]any
	if err := json.Unmarshal(first, &schema); err != nil {
		t.Fatalf("json.Unmarshal(input_schema): %v", err)
	}
	if schema["additionalProperties"] != false || schema["title"] != "Shelve a book" {
		t.Errorf("input_schema = %s, want the extra keywords' values carried as written", first)
	}
	if _, ok := schema["$defs"].(map[string]any)["shelf"]; !ok {
		t.Errorf("input_schema = %s, want $defs carried", first)
	}
}

// TestFunctionDeclarationToToolKeepsOneExtraKeywordOnTheSDKPath verifies that a schema with a
// single extra root keyword, which the SDK writes in a stable order on its own, is still returned
// through the SDK's typed fields, so its bytes are unchanged.
func TestFunctionDeclarationToToolKeepsOneExtraKeywordOnTheSDKPath(t *testing.T) {
	fd := &genai.FunctionDeclaration{
		Name: "shelveBook",
		ParametersJsonSchema: map[string]any{
			"type":                 "object",
			"additionalProperties": false,
			"properties":           map[string]any{"isbn": map[string]any{"type": "string"}},
		},
	}
	schema := FunctionDeclarationToTool(fd, map[string]string{}).OfTool.InputSchema
	if got, ok := schema.ExtraFields["additionalProperties"]; !ok || got != false {
		t.Errorf("ExtraFields = %v, want additionalProperties carried on the SDK's own path", schema.ExtraFields)
	}
	if _, ok := schema.Properties.(map[string]any)["isbn"]; !ok {
		t.Errorf("Properties = %v, want isbn", schema.Properties)
	}
}
