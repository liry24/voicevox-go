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

func TestSplitForStreaming(t *testing.T) {
	t.Run("empty and whitespace", func(t *testing.T) {
		if got := SplitForStreaming("  \r\n\t　 ", DefaultMaxRunes); len(got) != 0 {
			t.Fatalf("expected nil/empty, got %v", got)
		}
	})

	t.Run("single sentence under maxRunes stays single chunk", func(t *testing.T) {
		in := "こんにちは、ずんだもんなのだ。"
		got := SplitForStreaming(in, DefaultMaxRunes)
		if len(got) != 1 || got[0] != in {
			t.Fatalf("got %v, want [%q]", got, in)
		}
	})

	t.Run("coalesces ultra-short adjacent sentences", func(t *testing.T) {
		in := "えっ！本当？"
		got := SplitForStreaming(in, DefaultMaxRunes)
		if len(got) != 1 || got[0] != in {
			t.Fatalf("got %v, want [%q]", got, in)
		}
	})

	t.Run("coalesces short-to-medium 2-sentence chat under default 40/68 limits", func(t *testing.T) {
		in := "えっ！本当？それはすごいニュースですね。詳しく教えてください。"
		got := SplitForStreaming(in, DefaultMaxRunes)
		if len(got) != 1 || got[0] != in {
			t.Fatalf("got %q, want [%q]", got, in)
		}

		s1 := "ストリーミングテストです。"
		s2 := "二番目の文も合成します。"
		got2 := SplitForStreaming(s1+s2, DefaultMaxRunes)
		if len(got2) != 1 || got2[0] != s1+s2 {
			t.Fatalf("got %q, want [%q]", got2, s1+s2)
		}
	})

	t.Run("splits multi-sentence text exceeding default 68-rune merge cap at sentence boundary", func(t *testing.T) {
		s1 := "さっきの会議で決まった内容を確認しておくね。"
		s2 := "次のスプリントではストリーミング配信の遅延改善とキャッシュ設計を最優先課題として進める予定です。"
		got := SplitForStreaming(s1+s2, DefaultMaxRunes)
		if len(got) != 2 || got[0] != s1 || got[1] != s2 {
			t.Fatalf("got %q, want [%q %q]", got, s1, s2)
		}
	})

	t.Run("splits once lead sentence reaches default 40-rune min threshold", func(t *testing.T) {
		s1 := "今日はちょっと遅れてしまって本当にごめんね、今からすぐ合流するから少し待っててね。"
		s2 := "ありがとう、すぐ行くよ！"
		got := SplitForStreaming(s1+s2, DefaultMaxRunes)
		if len(got) != 2 || got[0] != s1 || got[1] != s2 {
			t.Fatalf("got %q, want [%q %q]", got, s1, s2)
		}
	})

	t.Run("does not pull long follow-up sentence into short lead sentence", func(t *testing.T) {
		s1 := "本日は晴天なり。"
		s2 := "音声合成のメモリ使用量と推論品質を確認するために、少し長めの日本語テキストを読み上げて、オンデマンド実行環境でのピークメモリと定常メモリの推移を検証しています。"
		got := SplitForStreaming(s1+s2, DefaultMaxRunes)
		if len(got) != 2 || got[0] != s1 || got[1] != s2 {
			t.Fatalf("got %q, want [%q %q]", got, s1, s2)
		}
	})

	t.Run("custom low limits coalesce short lead and preserve boundary semantics", func(t *testing.T) {
		extract := func(chunks []StreamChunk) []string {
			out := make([]string, len(chunks))
			for i, c := range chunks {
				out[i] = c.Text
			}
			return out
		}

		got1 := extract(SplitForStreamingChunksWithLimits("えっ！本当？それはすごいニュースですね。詳しく教えてください。", DefaultMaxRunes, 12, 32))
		want1 := []string{"えっ！本当？それはすごいニュースですね。", "詳しく教えてください。"}
		if len(got1) != len(want1) || got1[0] != want1[0] || got1[1] != want1[1] {
			t.Fatalf("custom lead coalesce got %q, want %q", got1, want1)
		}

		s1 := "「本当にこれで大丈夫なの！？」"
		s2 := "もちろん問題なく動作します。"
		got2 := extract(SplitForStreamingChunksWithLimits(s1+s2, DefaultMaxRunes, 12, 32))
		if len(got2) != 2 || got2[0] != s1 || got2[1] != s2 {
			t.Fatalf("closing brackets got %q, want [%q %q]", got2, s1, s2)
		}

		got3 := extract(SplitForStreamingChunksWithLimits("Hi! How are you? I am doing very well today.", DefaultMaxRunes, 12, 32))
		want3 := []string{"Hi! How are you?", "I am doing very well today."}
		if len(got3) != len(want3) || got3[0] != want3[0] || got3[1] != want3[1] {
			t.Fatalf("English spacing got %q, want %q", got3, want3)
		}

		p1 := "最初の段落のテキストを読み上げます"
		p2 := "次の段落のテキストを読み上げます"
		got4 := extract(SplitForStreamingChunksWithLimits(p1+"\r\n\r\n"+p2, DefaultMaxRunes, 12, 32))
		if len(got4) != 2 || got4[0] != p1 || got4[1] != p2 {
			t.Fatalf("multi-line paragraphs got %q, want [%q %q]", got4, p1, p2)
		}

		nbsp1 := "これは長い最初の文です。"
		nbsp2 := "これも長い二番目の文です。"
		got5 := extract(SplitForStreamingChunksWithLimits(nbsp1+"\u00A0"+nbsp2, DefaultMaxRunes, 12, 32))
		if len(got5) != 2 || got5[0] != nbsp1 || got5[1] != nbsp2 {
			t.Fatalf("NBSP between sentences got %q", got5)
		}

		in2 := "あなたは本当にそう思いますか？\"はい、もちろんです。\""
		got6 := extract(SplitForStreamingChunksWithLimits(in2, DefaultMaxRunes, 12, 32))
		want6 := []string{"あなたは本当にそう思いますか？", "\"はい、もちろんです。\""}
		if len(got6) != 2 || got6[0] != want6[0] || got6[1] != want6[1] {
			t.Fatalf("unspaced opening ASCII quote got %q, want %q", got6, want6)
		}

		in3 := "She asked, \"Are you sure?\" Yes, of course it works."
		got7 := extract(SplitForStreamingChunksWithLimits(in3, DefaultMaxRunes, 12, 32))
		want7 := []string{"She asked, \"Are you sure?\"", "Yes, of course it works."}
		if len(got7) != 2 || got7[0] != want7[0] || got7[1] != want7[1] {
			t.Fatalf("closed ASCII quote got %q, want %q", got7, want7)
		}

		m1 := "今日はとても良い天気ですね。"
		mid := "はい。"
		m3 := "これから新しい機能の動作を順番に詳しく確認していきましょう。"
		got8 := extract(SplitForStreamingChunksWithLimits(m1+mid+m3, DefaultMaxRunes, 12, 32))
		if len(got8) != 2 || got8[0] != m1+mid || got8[1] != m3 {
			t.Fatalf("isolated short middle sentence got %q", got8)
		}
	})

	t.Run("folds ultra-short trailing sentence within mergeLimit", func(t *testing.T) {
		in := "今日はとても良い天気ですね。はい。"
		got := SplitForStreaming(in, DefaultMaxRunes)
		if len(got) != 1 || got[0] != in {
			t.Fatalf("got %q, want [%q]", got, in)
		}
	})

	t.Run("enforces maxRunes on overlong single sentence and tiny maxRunes", func(t *testing.T) {
		in := strings.Repeat("漢", 250)
		got := SplitForStreaming(in, 95)
		if len(got) != 3 {
			t.Fatalf("expected 3 chunks, got %d", len(got))
		}
		for i, c := range got {
			if n := utf8.RuneCountInString(c); n == 0 || n > 95 {
				t.Fatalf("chunk %d rune count = %d, want 1..95", i, n)
			}
		}

		small := SplitForStreaming("これはテスト文です。二番目の文です。", 10)
		if len(small) != 2 || small[0] != "これはテスト文です。" || small[1] != "二番目の文です。" {
			t.Fatalf("small maxRunes got %q", small)
		}
	})

	t.Run("does not re-coalesce overlong subparts or fuse words across stripped spaces", func(t *testing.T) {
		longA := strings.Repeat("a", 90)
		got1 := SplitForStreaming("hello, world "+longA, 95)
		if len(got1) != 3 || got1[0] != "hello," || got1[1] != "world" || got1[2] != longA {
			t.Fatalf("comma+space overlong got %q", got1)
		}

		got2 := SplitForStreaming("foo"+strings.Repeat(" ", 95)+"bar", 95)
		if len(got2) != 2 || got2[0] != "foo" || got2[1] != "bar" {
			t.Fatalf("wide-space overlong got %q", got2)
		}

		got3 := SplitForStreaming("word1 abcdefghijklmno", 20)
		if len(got3) != 2 || got3[0] != "word1" || got3[1] != "abcdefghijklmno" {
			t.Fatalf("small maxRunes overlong got %q", got3)
		}

		longJa := strings.Repeat("あ", 90)
		got4 := SplitForStreamingChunks("本日は晴天なり。"+"音声合成のテスト、"+longJa, 95)
		if len(got4) != 3 ||
			got4[0].Text != "本日は晴天なり。" || !got4[0].SentenceEnd ||
			got4[1].Text != "音声合成のテスト、" || got4[1].SentenceEnd ||
			got4[2].Text != longJa || !got4[2].SentenceEnd {
			t.Fatalf("short lead + overlong clause got %+v", got4)
		}
	})

	t.Run("keeps Japanese quoted clauses intact", func(t *testing.T) {
		in1 := "「本当にこれで大丈夫ですか？」と彼は尋ねた。"
		if got := SplitForStreaming(in1, DefaultMaxRunes); len(got) != 1 || got[0] != in1 {
			t.Fatalf("quoted Japanese clause got %q, want [%q]", got, in1)
		}
	})
}

func TestSplitChunksSentenceBoundaries(t *testing.T) {
	t.Run("sentence boundary with closing quote preserves SentenceEnd", func(t *testing.T) {
		s1 := "「" + strings.Repeat("あ", 50) + "。」"
		s2 := strings.Repeat("い", 55) + "。"
		got := SplitChunks(s1+s2, 95)
		if len(got) != 2 || got[0].Text != s1 || !got[0].SentenceEnd || got[1].Text != s2 || !got[1].SentenceEnd {
			t.Fatalf("unexpected sentence SplitChunks: %+v", got)
		}
	})

	t.Run("clause punctuation split marks non-final chunk SentenceEnd=false", func(t *testing.T) {
		p1 := strings.Repeat("か", 60) + "、"
		p2 := strings.Repeat("き", 60) + "。"
		got := SplitChunks(p1+p2, 95)
		if len(got) != 2 || got[0].Text != p1 || got[0].SentenceEnd || got[1].Text != p2 || !got[1].SentenceEnd {
			t.Fatalf("unexpected clause SplitChunks: %+v", got)
		}
	})

	t.Run("hard cut marks intermediate chunks SentenceEnd=false and final true", func(t *testing.T) {
		got := SplitChunks(strings.Repeat("漢", 250), 95)
		if len(got) != 3 || got[0].SentenceEnd || got[1].SentenceEnd || !got[2].SentenceEnd {
			t.Fatalf("unexpected hard-cut SplitChunks: %+v", got)
		}
	})

	t.Run("paragraph split marks paragraph end SentenceEnd=true", func(t *testing.T) {
		p1 := strings.Repeat("あ", 50)
		p2 := strings.Repeat("い", 55)
		got := SplitChunks(p1+"\r\n\r\n"+p2, 95)
		if len(got) != 2 || !got[0].SentenceEnd || !got[1].SentenceEnd {
			t.Fatalf("unexpected paragraph SplitChunks: %+v", got)
		}
	})

	t.Run("quoted dialogue cut before Japanese quoting particle is not SentenceEnd", func(t *testing.T) {
		q := "「" + strings.Repeat("あ", 15) + "？」"
		tail := "と彼は静かに言った。"
		got := SplitChunks(q+tail, 20)
		if len(got) != 2 || got[0].Text != q || got[0].SentenceEnd || got[1].Text != tail || !got[1].SentenceEnd {
			t.Fatalf("unexpected quoted-clause SplitChunks: %+v", got)
		}
	})

	t.Run("sentence punct at exact maxRunes-1 before closing bracket is not SentenceEnd", func(t *testing.T) {
		got := SplitChunks("あいうえおかきくけ。」と言った。", 10)
		if len(got) != 2 || got[0].Text != "あいうえおかきくけ。" || got[0].SentenceEnd || got[1].Text != "」と言った。" || !got[1].SentenceEnd {
			t.Fatalf("unexpected closing-bracket spill SplitChunks: %+v", got)
		}
	})
}
