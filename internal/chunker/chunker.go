package chunker

import (
	"strings"
	"unicode/utf8"
)

// DefaultMaxRunes caps each synthesis chunk to keep ONNX BFCArena memory bounded.
const DefaultMaxRunes = 95

// Split divides text into synthesis-safe chunks of at most maxRunes runes,
// preferring sentence boundaries, then clause punctuation, then whitespace,
// and falling back to a rune-aligned hard cut.
func Split(text string, maxRunes int) []string {
	if maxRunes <= 0 {
		maxRunes = DefaultMaxRunes
	}

	normalized := strings.ReplaceAll(text, "\r\n", "\n")
	normalized = strings.ReplaceAll(normalized, "\r", "\n")
	normalized = strings.TrimSpace(normalized)
	if normalized == "" {
		return nil
	}

	if utf8.RuneCountInString(normalized) <= maxRunes {
		return []string{normalized}
	}

	paragraphs := strings.Split(normalized, "\n")
	var chunks []string

	for _, para := range paragraphs {
		para = strings.TrimSpace(para)
		if para == "" {
			continue
		}

		runes := []rune(para)
		for len(runes) > maxRunes {
			cut := findSplitIndex(runes, maxRunes)
			part := strings.TrimSpace(string(runes[:cut]))
			if part != "" {
				chunks = append(chunks, part)
			}
			runes = trimLeadingSpaces(runes[cut:])
		}
		if len(runes) > 0 {
			part := strings.TrimSpace(string(runes))
			if part != "" {
				chunks = append(chunks, part)
			}
		}
	}

	return chunks
}

func findSplitIndex(runes []rune, maxRunes int) int {
	limit := maxRunes
	if limit > len(runes) {
		limit = len(runes)
	}

	// Tier 1: sentence-ending punctuation.
	for i := limit - 1; i >= 1; i-- {
		if isSentenceEnd(runes[i]) {
			return extendClosingPunct(runes, i+1, limit)
		}
	}

	// Tier 2: clause-level punctuation.
	for i := limit - 1; i >= 1; i-- {
		if isClausePunct(runes[i]) {
			return extendClosingPunct(runes, i+1, limit)
		}
	}

	// Tier 3: whitespace boundary.
	for i := limit - 1; i >= 1; i-- {
		if isSpace(runes[i]) {
			return i
		}
	}

	// Tier 4: hard rune cut.
	return limit
}

func extendClosingPunct(runes []rune, idx, limit int) int {
	for idx < limit && isClosingBracket(runes[idx]) {
		idx++
	}
	return idx
}

func isSentenceEnd(r rune) bool {
	switch r {
	case '。', '！', '？', '!', '?', '．':
		return true
	default:
		return false
	}
}

func isClausePunct(r rune) bool {
	switch r {
	case '、', '，', ',', '；', ';', '：', ':', '…', '—', '・':
		return true
	default:
		return false
	}
}

func isClosingBracket(r rune) bool {
	switch r {
	case '」', '』', '）', ')', '"', '\'', '】', '］', ']':
		return true
	default:
		return false
	}
}

func isSpace(r rune) bool {
	return r == ' ' || r == '\t' || r == '　'
}

func trimLeadingSpaces(runes []rune) []rune {
	i := 0
	for i < len(runes) && isSpace(runes[i]) {
		i++
	}
	return runes[i:]
}
