"""SignSpeak AI - reverse pipeline: speech (or text) -> sequence of stored sign clips.

Steps: transcribe (Whisper) -> clean text -> match words to the sign vocabulary ->
join the matching clips into one video.

Command line (no microphone needed):
    python src/speech_to_sign.py --text "I am happy but the music is loud"
    python src/speech_to_sign.py --audio my_voice.wav
Needs:  pip install faster-whisper imageio-ffmpeg   (Whisper is only needed for --audio)
"""
import argparse
import difflib
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

INDEX_PATH = "assets/sign_clips/index.json"

# Small words that have no sign of their own in this prototype.
STOPWORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being", "to", "of",
    "and", "or", "but", "so", "that", "this", "these", "those", "it", "its", "i", "me",
    "my", "we", "us", "our", "he", "she", "they", "them", "their", "in", "on", "at", "for",
    "with", "by", "as", "do", "does", "did", "will", "would", "can", "could", "um", "uh",
    "please", "very", "really", "just", "there", "here",
}
# Only used when the target word really exists in the sign library.
SYNONYMS = {
    "glad": "happy", "joyful": "happy", "cheerful": "happy", "pleased": "happy",
    "unhappy": "sad", "upset": "sad", "noisy": "loud", "silent": "quiet", "calm": "quiet",
    "pretty": "beautiful", "lovely": "beautiful", "gorgeous": "beautiful",
    "hideous": "ugly",
}


def load_index(path=INDEX_PATH):
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise RuntimeError("ffmpeg not found. Run:  pip install imageio-ffmpeg")


_whisper = {}


def load_audio(path):
    """Any audio file -> 16 kHz mono float array, decoded with ffmpeg (no PyAV needed)."""
    cmd = [ffmpeg_exe(), "-loglevel", "error", "-i", str(path),
           "-f", "s16le", "-ac", "1", "-ar", "16000", "-"]
    done = subprocess.run(cmd, capture_output=True)
    if done.returncode != 0 or not done.stdout:
        raise RuntimeError("Could not read the audio: " + done.stderr.decode(errors="ignore"))
    return np.frombuffer(done.stdout, np.int16).astype(np.float32) / 32768.0


def transcribe(audio_path, model_size="base"):
    """Speech -> English text. The first call downloads the model (about 150 MB)."""
    from faster_whisper import WhisperModel  # pip install faster-whisper
    if model_size not in _whisper:
        _whisper[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = _whisper[model_size].transcribe(load_audio(audio_path), language="en",
                                                  vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()


def _variants(tok):
    """Simple plural / tense variants: 'happily' is not handled, 'sads' -> 'sad'."""
    out = [tok]
    for suf, rep in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"),
                     ("ing", ""), ("ing", "e")):
        if tok.endswith(suf) and len(tok) > len(suf) + 2:
            out.append(tok[: -len(suf)] + rep)
    return out


def match_text(text, vocab):
    """Returns (matches, skipped). Each match: {heard, word, how}; word is None if no sign."""
    vocab = set(vocab)
    tokens = re.findall(r"[a-z']+", text.lower())
    matches, skipped, i = [], [], 0
    while i < len(tokens):
        # 1. longest phrase first, e.g. "thank you"
        hit = None
        for n in (3, 2):
            phrase = " ".join(tokens[i:i + n])
            if len(tokens[i:i + n]) == n and phrase in vocab:
                hit = (n, phrase)
                break
        if hit:
            matches.append({"heard": hit[1], "word": hit[1], "how": "exact"})
            i += hit[0]
            continue
        tok = tokens[i]
        i += 1
        if tok in vocab:
            matches.append({"heard": tok, "word": tok, "how": "exact"})
        elif tok in STOPWORDS:
            skipped.append(tok)
        elif SYNONYMS.get(tok) in vocab:
            matches.append({"heard": tok, "word": SYNONYMS[tok], "how": "synonym"})
        else:
            stem = next((v for v in _variants(tok)[1:] if v in vocab), None)
            fuzzy = difflib.get_close_matches(tok, vocab, n=1, cutoff=0.88) if len(tok) >= 4 else []
            if stem:
                matches.append({"heard": tok, "word": stem, "how": "stem"})
            elif fuzzy:
                matches.append({"heard": tok, "word": fuzzy[0], "how": "similar spelling"})
            else:
                matches.append({"heard": tok, "word": None, "how": "no sign stored"})
    return matches, skipped


def _quote(path):
    """Escape a path for ffmpeg's concat list file."""
    return path.as_posix().replace("'", "'\\''")


def make_playlist(words, index, out_dir="outputs/tmp"):
    """Join the clips for `words` into one mp4 and return its path."""
    files = [Path(index[w]["file"]).resolve() for w in words]
    name = hashlib.md5("|".join(words).encode()).hexdigest()[:12]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"playlist_{name}.mp4"
    if target.exists():
        return target
    listing = out_dir / f"playlist_{name}.txt"
    lines = [f"file '{_quote(f)}'\n" for f in files]
    listing.write_text("".join(lines), encoding="utf-8")
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
           "-i", str(listing), "-c", "copy", str(target)]
    if subprocess.run(cmd).returncode != 0:
        raise RuntimeError("Could not join the clips.")
    return target


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--audio")
    ap.add_argument("--index", default=INDEX_PATH)
    a = ap.parse_args()

    index = load_index(a.index)
    if not index:
        raise SystemExit("No clip library. Run  python src/build_clip_library.py  first.")
    text = a.text if a.text else transcribe(a.audio)
    print("Text:", text)
    matches, skipped = match_text(text, index.keys())
    for m in matches:
        print(f"  {m['heard']:<14} -> {m['word'] or '-':<14} ({m['how']})")
    if skipped:
        print("Skipped small words:", ", ".join(skipped))
    words = [m["word"] for m in matches if m["word"]]
    if words:
        print("Playlist video:", make_playlist(words, index))
    else:
        print("No words with a stored sign.")


if __name__ == "__main__":
    main()