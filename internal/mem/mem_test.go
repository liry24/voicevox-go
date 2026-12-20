package mem

import "testing"

func TestParseStatmRSSBytes(t *testing.T) {
	tests := []struct {
		name     string
		content  string
		pageSize int
		want     uint64
		wantErr  bool
	}{
		{
			name:     "valid statm",
			content:  "123456 8192 2048 100 0 4096 0\n",
			pageSize: 4096,
			want:     8192 * 4096,
		},
		{
			name:     "zero resident pages",
			content:  "100 0 0 0 0 0 0",
			pageSize: 4096,
			want:     0,
		},
		{
			name:     "malformed short line",
			content:  "123456",
			pageSize: 4096,
			wantErr:  true,
		},
		{
			name:     "invalid number",
			content:  "123456 abc 0",
			pageSize: 4096,
			wantErr:  true,
		},
		{
			name:     "invalid page size",
			content:  "100 10 0",
			pageSize: 0,
			wantErr:  true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseStatmRSSBytes(tc.content, tc.pageSize)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got nil (value=%d)", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("got %d, want %d", got, tc.want)
			}
		})
	}
}

func TestAllocator(t *testing.T) {
	got := Allocator()
	switch got {
	case "jemalloc", "glibc", "go":
	default:
		t.Fatalf("unexpected Allocator() = %q", got)
	}
	if recGot := (DefaultReclaimer{}).Allocator(); recGot != got {
		t.Fatalf("DefaultReclaimer.Allocator() = %q, want %q", recGot, got)
	}
}

func TestPurgeAllocatorAndPurgeAll(t *testing.T) {
	if err := PurgeAllocator(); err != nil {
		t.Fatalf("PurgeAllocator: %v", err)
	}
	if err := (DefaultReclaimer{}).PurgeAllocator(); err != nil {
		t.Fatalf("DefaultReclaimer.PurgeAllocator: %v", err)
	}
	if err := PurgeAll(); err != nil {
		t.Fatalf("PurgeAll: %v", err)
	}
}
