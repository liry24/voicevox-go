package chunker

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestSplit(t *testing.T) {
	t.Run("empty and whitespace", func(t *testing.T) {
		if got := Split("  \r\n\t　 ", DefaultMaxRunes); len(got) != 0 {
			t.Fatalf("expected nil/empty, got %v", got)
		}
	})

	t.Run("short text stays single chunk", func(t *testing.T) {
		in := "こんにちは、ずんだもんなのだ。"
		got := Split(in, DefaultMaxRunes)
		if len(got) != 1 || got[0] != in {
			t.Fatalf("got %v, want [%q]", got, in)
		}
	})

	t.Run("exact boundary stays single chunk", func(t *testing.T) {
		in := strings.Repeat("あ", 95)
		got := Split(in, DefaultMaxRunes)
		if len(got) != 1 || got[0] != in {
			t.Fatalf("expected single 95-rune chunk, got %d chunks", len(got))
		}
	})

	t.Run("prefers sentence boundary including closing quote", func(t *testing.T) {
		s1 := "「" + strings.Repeat("あ", 50) + "。」"
		s2 := strings.Repeat("い", 55) + "。"
		got := Split(s1+s2, 95)
		if len(got) != 2 {
			t.Fatalf("expected 2 chunks, got %d: %v", len(got), got)
		}
		if got[0] != s1 || got[1] != s2 {
			t.Fatalf("unexpected split:\n0: %q\n1: %q", got[0], got[1])
		}
	})

	t.Run("falls back to clause punctuation", func(t *testing.T) {
		p1 := strings.Repeat("か", 60) + "、"
		p2 := strings.Repeat("き", 60) + "。"
		got := Split(p1+p2, 95)
		if len(got) != 2 {
			t.Fatalf("expected 2 chunks, got %d: %v", len(got), got)
		}
		if got[0] != p1 || got[1] != p2 {
			t.Fatalf("unexpected clause split: %v", got)
		}
	})

	t.Run("falls back to whitespace", func(t *testing.T) {
		p1 := strings.Repeat("a", 60)
		p2 := strings.Repeat("b", 60)
		got := Split(p1+" "+p2, 95)
		if len(got) != 2 {
			t.Fatalf("expected 2 chunks, got %d: %v", len(got), got)
		}
		if got[0] != p1 || got[1] != p2 {
			t.Fatalf("unexpected space split: %v", got)
		}
	})

	t.Run("hard cuts punctuation-free text safely in UTF-8 runes", func(t *testing.T) {
		in := strings.Repeat("漢", 250)
		got := Split(in, 95)
		if len(got) != 3 {
			t.Fatalf("expected 3 chunks, got %d", len(got))
		}
		var joined strings.Builder
		for i, c := range got {
			if !utf8.ValidString(c) {
				t.Fatalf("chunk %d invalid UTF-8", i)
			}
			n := utf8.RuneCountInString(c)
			if n == 0 || n > 95 {
				t.Fatalf("chunk %d rune count = %d, want 1..95", i, n)
			}
			joined.WriteString(c)
		}
		if joined.String() != in {
			t.Fatal("rejoined text does not match original")
		}
	})

	t.Run("splits paragraphs across CRLF", func(t *testing.T) {
		p1 := strings.Repeat("あ", 50)
		p2 := strings.Repeat("い", 55)
		got := Split(p1+"\r\n\r\n"+p2, 95)
		if len(got) != 2 || got[0] != p1 || got[1] != p2 {
			t.Fatalf("unexpected paragraph split: %v", got)
		}
	})
}
