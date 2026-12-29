package chunker

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	// DefaultMaxRunes caps each synthesis chunk to keep ONNX BFCArena memory bounded.
	DefaultMaxRunes = 95

	// DefaultMinStreamChunkRunes is the minimum preferred rune length before emitting
	// a sentence-boundary split in streaming mode, keeping typical 1-2 sentence chat messages
	// intact (avoiding double OpenJTalk/padding/margin overhead) while still splitting long texts.
	DefaultMinStreamChunkRunes = 40

	// DefaultMinStreamTailRunes is the minimum preferred rune length for an isolated
	// short sentence in streaming mode before folding it into the preceding chunk.
	DefaultMinStreamTailRunes = 6

	// DefaultMaxMergedStreamChunkRunes caps the combined rune length when coalescing
	// short adjacent sentences in streaming mode so long multi-sentence messages still split
	// before triggering a large GenerateFullIntermediate TTFB/HWM spike.
	DefaultMaxMergedStreamChunkRunes = 68
)

// StreamChunk represents one streaming synthesis chunk together with whether it ends
// at a natural sentence or paragraph boundary (as opposed to a mid-sentence overlong cut).
type StreamChunk struct {
	Text        string
	SentenceEnd bool
}

// Split divides text into synthesis-safe chunks of at most maxRunes runes,
// preferring sentence boundaries, then clause punctuation, then whitespace,
// and falling back to a rune-aligned hard cut.
func Split(text string, maxRunes int) []string {
	streamChunks := SplitChunks(text, maxRunes)
	if len(streamChunks) == 0 {
		return nil
	}
	chunks := make([]string, len(streamChunks))
	for i, c := range streamChunks {
		chunks[i] = c.Text
	}
	return chunks
}

// SplitChunks behaves identically to Split while also reporting whether each chunk terminates
// at a natural sentence or paragraph boundary so buffered (stream=false) multi-chunk synthesis
// preserves inter-sentence pauses without inserting silence on mid-sentence cuts.
func SplitChunks(text string, maxRunes int) []StreamChunk {
	if maxRunes <= 0 {
		maxRunes = DefaultMaxRunes
	}

	normalized := normalizeText(text)
	if normalized == "" {
		return nil
	}

	if utf8.RuneCountInString(normalized) <= maxRunes {
		return []StreamChunk{{
			Text:        normalized,
			SentenceEnd: true,
		}}
	}

	paragraphs := strings.Split(normalized, "\n")
	var chunks []StreamChunk

	for _, para := range paragraphs {
		para = strings.TrimSpace(para)
		if para == "" {
			continue
		}

		subParts := appendOverlongRunes(nil, []rune(para), maxRunes)
		for j, part := range subParts {
			isParaEnd := j == len(subParts)-1
			var nextRunes []rune
			if j+1 < len(subParts) {
				nextRunes = []rune(subParts[j+1])
			}
			nextStartsClosingBracket := len(nextRunes) > 0 && isClosingBracket(nextRunes[0])
			nextStartsQuoteParticle := len(nextRunes) > 0 && startsWithJapaneseQuotingParticle(nextRunes)
			chunks = append(chunks, StreamChunk{
				Text:        part,
				SentenceEnd: isParaEnd || (endsWithSentencePunct(part) && !nextStartsClosingBracket && !(endsWithDialogueQuote(part) && nextStartsQuoteParticle)),
			})
		}
	}

	return chunks
}

func endsWithDialogueQuote(s string) bool {
	r, _ := utf8.DecodeLastRuneInString(s)
	return r == '」' || r == '』'
}

func endsWithSentencePunct(s string) bool {
	runes := []rune(s)
	i := len(runes) - 1
	for i >= 0 && isClosingBracket(runes[i]) {
		i--
	}
	return i >= 0 && isSentenceEnd(runes[i])
}

type streamSegment struct {
	text         string
	runes        int
	sepBefore    string
	coalesceable bool
	sentenceEnd  bool
}

// SplitForStreaming divides text for progressive streaming synthesis.
//
// Unlike Split, multi-sentence inputs at or below maxRunes are also split on sentence
// boundaries (。/！/？/!/?/．/\n) so the first sentence can run audio-feature inference
// and start emitting audio while later sentences are prefetched in the background.
// Ultra-short adjacent sentences are coalesced within DefaultMaxMergedStreamChunkRunes
// to avoid prosody fragmentation and unnecessary per-chunk overhead.
func SplitForStreaming(text string, maxRunes int) []string {
	streamChunks := SplitForStreamingChunks(text, maxRunes)
	if len(streamChunks) == 0 {
		return nil
	}
	chunks := make([]string, len(streamChunks))
	for i, c := range streamChunks {
		chunks[i] = c.Text
	}
	return chunks
}

// SplitForStreamingChunks behaves identically to SplitForStreaming while also reporting
// whether each chunk terminates at a natural sentence/paragraph boundary so callers can
// preserve natural inter-sentence pauses without inserting silence on mid-sentence cuts.
func SplitForStreamingChunks(text string, maxRunes int) []StreamChunk {
	return SplitForStreamingChunksWithLimits(text, maxRunes, DefaultMinStreamChunkRunes, DefaultMaxMergedStreamChunkRunes)
}

// SplitForStreamingChunksWithLimits behaves identically to SplitForStreamingChunks while allowing
// callers to customize the minimum sentence chunk length and merge cap.
func SplitForStreamingChunksWithLimits(text string, maxRunes, minChunkRunes, maxMergedRunes int) []StreamChunk {
	if maxRunes <= 0 {
		maxRunes = DefaultMaxRunes
	}
	if minChunkRunes <= 0 {
		minChunkRunes = DefaultMinStreamChunkRunes
	}
	if maxMergedRunes <= 0 {
		maxMergedRunes = DefaultMaxMergedStreamChunkRunes
	}
	if maxMergedRunes < minChunkRunes {
		maxMergedRunes = minChunkRunes
	}

	normalized := normalizeText(text)
	if normalized == "" {
		return nil
	}

	minRunes := min(minChunkRunes, maxRunes)
	minTailRunes := min(DefaultMinStreamTailRunes, maxRunes)
	mergeLimit := min(maxMergedRunes, maxRunes)

	paragraphs := strings.Split(normalized, "\n")
	var segments []streamSegment

	for _, para := range paragraphs {
		para = strings.TrimSpace(para)
		if para == "" {
			continue
		}
		paraSep := ""
		if len(segments) > 0 {
			paraSep = "\n"
		}
		segments = appendParagraphStreamSegments(segments, []rune(para), maxRunes, paraSep)
	}

	if len(segments) == 0 {
		return nil
	}
	if len(segments) == 1 {
		return []StreamChunk{{Text: segments[0].text, SentenceEnd: segments[0].sentenceEnd}}
	}

	// Forward & backward coalesce over intact (coalesceable) sentence segments only.
	// Overlong mid-sentence fragments emitted by appendOverlongRunes are never re-merged
	// so whitespace stripped at split boundaries cannot fuse words or glue a short sentence
	// onto an incomplete clause fragment.
	coalesced := make([]streamSegment, 0, len(segments))
	emitOrFold := func(seg streamSegment) {
		if seg.coalesceable && seg.runes < minTailRunes && len(coalesced) > 0 {
			prev := &coalesced[len(coalesced)-1]
			sepRunes := utf8.RuneCountInString(seg.sepBefore)
			if prev.coalesceable && prev.runes+sepRunes+seg.runes <= mergeLimit {
				prev.text = prev.text + seg.sepBefore + seg.text
				prev.runes += sepRunes + seg.runes
				prev.sentenceEnd = seg.sentenceEnd
				return
			}
		}
		coalesced = append(coalesced, seg)
	}

	cur := segments[0]
	for _, next := range segments[1:] {
		sepRunes := utf8.RuneCountInString(next.sepBefore)
		if cur.coalesceable && next.coalesceable && cur.runes < minRunes && cur.runes+sepRunes+next.runes <= mergeLimit {
			cur.text = cur.text + next.sepBefore + next.text
			cur.runes += sepRunes + next.runes
			cur.sentenceEnd = next.sentenceEnd
			continue
		}
		emitOrFold(cur)
		cur = next
	}
	emitOrFold(cur)

	chunks := make([]StreamChunk, len(coalesced))
	for i, seg := range coalesced {
		chunks[i] = StreamChunk{
			Text:        seg.text,
			SentenceEnd: seg.sentenceEnd,
		}
	}
	return chunks
}

func normalizeText(text string) string {
	normalized := strings.ReplaceAll(text, "\r\n", "\n")
	normalized = strings.ReplaceAll(normalized, "\r", "\n")
	return strings.TrimSpace(normalized)
}

func appendOverlongRunes(chunks []string, runes []rune, maxRunes int) []string {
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
	return chunks
}

func appendParagraphStreamSegments(segments []streamSegment, runes []rune, maxRunes int, firstSep string) []streamSegment {
	prevEnd := 0
	isFirst := true
	i := 0
	for i < len(runes) {
		for i < len(runes) && isSpace(runes[i]) {
			i++
		}
		if i >= len(runes) {
			break
		}
		segStart := i
		for i < len(runes) {
			for i < len(runes) && !isSentenceEnd(runes[i]) {
				i++
			}
			if i >= len(runes) {
				break
			}
			i++
			closedDialogueQuote := false
			for i < len(runes) {
				r := runes[i]
				if isSentenceEnd(r) || isUnambiguousClosingBracket(r) {
					if r == '」' || r == '』' {
						closedDialogueQuote = true
					}
					i++
					continue
				}
				if (r == '"' || r == '\'') && hasOddQuoteCount(runes[segStart:i], r) {
					i++
					continue
				}
				break
			}
			// Keep Japanese quoted clauses like 「本当？」と彼は尋ねた。 intact.
			if closedDialogueQuote && startsWithJapaneseQuotingParticle(runes[i:]) {
				continue
			}
			break
		}

		segEnd := i
		for segEnd > segStart && isSpace(runes[segEnd-1]) {
			segEnd--
		}
		if segEnd <= segStart {
			continue
		}

		sep := firstSep
		if !isFirst {
			sep = string(runes[prevEnd:segStart])
		}
		isFirst = false
		prevEnd = segEnd

		segRunes := runes[segStart:segEnd]
		if len(segRunes) <= maxRunes {
			part := string(segRunes)
			segments = append(segments, streamSegment{
				text:         part,
				runes:        len(segRunes),
				sepBefore:    sep,
				coalesceable: true,
				sentenceEnd:  true,
			})
			continue
		}

		subParts := appendOverlongRunes(nil, segRunes, maxRunes)
		for j, part := range subParts {
			subSep := ""
			if j == 0 {
				subSep = sep
			}
			segments = append(segments, streamSegment{
				text:         part,
				runes:        utf8.RuneCountInString(part),
				sepBefore:    subSep,
				coalesceable: false,
				sentenceEnd:  j == len(subParts)-1,
			})
		}
	}
	return segments
}

func hasOddQuoteCount(runes []rune, quote rune) bool {
	count := 0
	for _, r := range runes {
		if r == quote {
			count++
		}
	}
	return count%2 == 1
}

func startsWithJapaneseQuotingParticle(runes []rune) bool {
	if len(runes) == 0 {
		return false
	}
	if runes[0] == 'と' {
		return true
	}
	return len(runes) >= 2 && runes[0] == 'っ' && runes[1] == 'て'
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

func isUnambiguousClosingBracket(r rune) bool {
	switch r {
	case '」', '』', '）', ')', '】', '］', ']':
		return true
	default:
		return false
	}
}

func isClosingBracket(r rune) bool {
	return isUnambiguousClosingBracket(r) || r == '"' || r == '\''
}

func isSpace(r rune) bool {
	return unicode.IsSpace(r) && r != '\n'
}

func trimLeadingSpaces(runes []rune) []rune {
	i := 0
	for i < len(runes) && isSpace(runes[i]) {
		i++
	}
	return runes[i:]
}
