package evalgo

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"unicode/utf8"

	"github.com/daescha/presidio-go/analyzer"
	"github.com/daescha/presidio-go/eval"
	"github.com/daescha/presidio-go/ner/hashner"
)

const presidio = "../../presidio-go"

// TestPerLanguage scores PERSON/LOCATION/ORGANIZATION per language on $EVAL with the exports under $MODELS/<lang>.
func TestPerLanguage(t *testing.T) {
	root := os.Getenv("MODELS")
	registry, err := os.ReadFile(filepath.Join(presidio, "testdata/registry/precision.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	set := os.Getenv("EVAL")
	if set == "" {
		set = filepath.Join(presidio, "testdata/eval_gretel.jsonl.gz")
	}
	docs, err := eval.Load(set)
	if err != nil {
		t.Fatal(err)
	}
	for _, lang := range []string{"en", "de", "es", "fr", "it", "nl", "sv", "pt", "pl", "fi", "tr", "ru", "zh"} {
		if _, err := os.Stat(filepath.Join(root, lang)); err != nil {
			continue
		}
		r, err := hashner.New(map[string]string{lang: filepath.Join(root, lang)})
		if err != nil {
			t.Fatal(err)
		}
		a, err := analyzer.New(analyzer.WithLanguages(lang), analyzer.WithRegistry(registry), analyzer.WithRecognizers(r))
		if err != nil {
			t.Fatal(err)
		}
		var sub []eval.Doc
		runes := 0
		for _, d := range docs {
			if d.Language == lang {
				sub = append(sub, d)
				runes += utf8.RuneCountInString(d.Text)
			}
		}
		rep, err := eval.Run(context.Background(), a, sub)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range []string{"PERSON", "LOCATION", "ORGANIZATION"} {
			if c := rep.Entities[e]; c != nil {
				t.Logf("%s %-13s recall %.3f precision %.3f gold %d", lang, e, c.Recall(), c.Precision(), c.Gold)
			}
		}
		r.Close()
	}
}
