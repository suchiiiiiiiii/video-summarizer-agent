from core.rag_engine import format_context, keep_valid_citations
from core.sessions import RateLimiter, SessionStore
from core.transcriber import Segment, fmt_ts, offset_segments, segments_to_timed_text
from core.vector_store import build_windows, rrf
from utils.audio_processor import source_key, youtube_id


def test_fmt_ts():
    assert fmt_ts(0) == "00:00"
    assert fmt_ts(75.9) == "01:15"
    assert fmt_ts(3725) == "1:02:05"


def test_offset_segments_shift_to_absolute_time():
    raw = [{"start": 1.0, "end": 3.5, "text": " hello "}, {"start": 4, "end": 5, "text": "  "}]
    out = offset_segments(raw, offset=600)
    assert out == [Segment(601.0, 603.5, "hello")]


def test_timed_text():
    segs = [Segment(0, 2, "a"), Segment(62, 64, "b")]
    assert segments_to_timed_text(segs) == "[00:00] a\n[01:02] b"


def test_windows_keep_timestamps_and_overlap():
    segs = [Segment(i * 10, i * 10 + 9, "x" * 250) for i in range(5)]
    windows = build_windows(segs, max_chars=600)
    assert windows[0]["start"] == 0
    assert windows[-1]["end"] == 49
    assert all(len(w["text"]) <= 760 for w in windows)
    assert windows[1]["start"] == windows[0]["end"] - 9  # one-segment overlap


def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [3, 1, 4]])[0] == 1
    assert set(rrf([[1], [2]])) == {1, 2}


def test_invalid_citations_are_removed():
    windows = [{"start": 65, "end": 80, "text": "t"}]
    assert format_context(windows).startswith("[01:05]")
    assert keep_valid_citations("Yes [01:05] and [09:99]", windows) == "Yes [01:05] and "


def test_youtube_keys():
    assert youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=3") == "dQw4w9WgXcQ"
    assert youtube_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert source_key("https://youtu.be/dQw4w9WgXcQ") == "yt_dQw4w9WgXcQ"


def test_session_store_expires_and_bounds():
    now = [0.0]
    store = SessionStore(ttl_seconds=10, max_sessions=2, clock=lambda: now[0])
    store.put("a", 1)
    store.put("b", 2)
    store.put("c", 3)
    assert store.get("a") is None and store.get("c") == 3
    now[0] = 11
    assert store.get("b") is None


def test_rate_limiter():
    now = [0.0]
    rl = RateLimiter(limit=2, window=60, clock=lambda: now[0])
    assert rl.allow("ip") and rl.allow("ip") and not rl.allow("ip")
    now[0] = 61
    assert rl.allow("ip")
