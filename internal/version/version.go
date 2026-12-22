package version

// Version is the semantic version of voicevox-go, injected at build time via -ldflags.
var Version = "0.0.0-dev"

const (
	// CoreVersion is the pinned voicevox_core version.
	CoreVersion = "0.17.1"

	// OnnxRuntimeVersion is the pinned voicevox_onnxruntime version.
	OnnxRuntimeVersion = "1.23.2"

	// OpenJtalkDicVersion is the pinned Open JTalk UTF-8 dictionary version.
	OpenJtalkDicVersion = "1.11"
)
