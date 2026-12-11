"""Time a running server end to end: fixed lines, fixed seed, wall time against audio length.

Adapted from drewlindsey/Chatterbox-TTS-Server benchmarks/server_bench.py (MIT). Standard
library only, so it runs from any machine that can reach the server, Windows included.

Two passes, both after two warm-up requests:
  lines    each short line sent to /v1/audio/speech --reps times; per-line wall time, audio
           length and real-time factor (RTF = wall / audio; lower is faster).
  podcast  one long multi-speaker script sent turn by turn to /tts with split_text on, so
           every turn is several chunks. This is the pass the voice-conditioning cache
           should move, since the stock engine re-encodes the voice on every chunk.

  python benchmarks/server_bench.py [--url URL] [--voices Emily.wav,Adrian.wav,Alice.wav]
                                    [--reps 3] [--script FILE] [--label NAME]
                                    [--out DIR] [--json FILE]

--script takes a text file of "Voice.wav|text" lines (a podcast segment); without it a built-in
three-voice script is used. --out saves the first take of every line/turn as WAV, for listening.
--json appends one result record per run, so variants (stock, cache, graph...) can be compared.
TTS_BASE_URL sets the default URL (http://127.0.0.1:8004).

To compare the fast path: restart the server with TTS_T3_GRAPH=on (and/or TTS_SLIM=on) and run
again with a different --label; /api/model-info's "fast_path" says whether the graph actually
installed or fell back.
"""
import argparse
import datetime
import io
import json
import os
import sys
import time
import urllib.request
import wave

LINES = [
    "Morning! It's going to rain around noon, so grab a jacket.",
    "The garage door has been open for twenty minutes. Want me to close it?",
    "Okay, I added oat milk and eggs to the grocery list.",
    "Your build finished. Two tests failed in the scheduler package, and the rest passed.",
    "Honestly? I think that's a great idea. [chuckle] Let's try it tonight.",
    "Someone is at the front door. It looks like a delivery, and they left a box on the porch.",
]

PODCAST = [
    (0, "Welcome back to the show. Today we are talking about something that sounds boring "
        "but turns out to matter a lot: how small teams decide what to build next. We have "
        "two guests, and both of them have strong opinions."),
    (1, "Thanks for having me. I'll start with the unpopular take. Most roadmaps are wish lists. "
        "They describe what people hope will happen, not what the team can actually ship in "
        "the time they have, with the people they have."),
    (2, "I mostly agree, but I'd push back on one thing. A wish list is still useful if everyone "
        "knows it's a wish list. The problem starts when someone upstairs reads it as a promise "
        "and plans a launch around it."),
    (0, "So where does that leave a team of five? You can't plan nothing, and you can't plan "
        "everything. What does a good week look like for you?"),
    (1, "A good week has one thing that has to ship, two things that would be nice, and a "
        "clear agreement about what gets dropped first when something breaks. And something "
        "always breaks."),
    (2, "And the dropped thing has to be named on Monday, not discovered on Friday. That's the "
        "whole trick, honestly. Decide what you'll give up before you're tired."),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default=os.environ.get("TTS_BASE_URL", "http://127.0.0.1:8004"))
    ap.add_argument("--voices", default="Emily.wav,Adrian.wav,Alice.wav",
                    help="comma-separated predefined voice files; the first is used for --lines")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk-size", type=int, default=120)
    ap.add_argument("--script", default="", help='text file of "Voice.wav|text" podcast turns')
    ap.add_argument("--skip-lines", action="store_true")
    ap.add_argument("--skip-podcast", action="store_true")
    ap.add_argument("--label", default="", help="name for this variant in the output/JSON")
    ap.add_argument("--out", default="", help="directory for each line's first take")
    ap.add_argument("--json", default="", help="append a result record to this JSONL file")
    a = ap.parse_args()
    base = a.url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    voices = [v.strip() for v in a.voices.split(",") if v.strip()]

    def get(path):
        with urllib.request.urlopen(base + path, timeout=10) as r:
            return json.loads(r.read())

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=900) as r:
            return r.read()

    def timed(path, body):
        start = time.perf_counter()
        data = post(path, body)
        wall = time.perf_counter() - start
        with wave.open(io.BytesIO(data)) as w:
            audio = w.getnframes() / w.getframerate()
        return wall, audio, data

    def speak(text, voice):
        return timed("/v1/audio/speech", {"model": "chatterbox", "input": text, "voice": voice,
                                          "response_format": "wav", "seed": a.seed})

    def tts(text, voice):
        return timed("/tts", {"text": text, "voice_mode": "predefined", "predefined_voice_id": voice,
                              "output_format": "wav", "split_text": True,
                              "chunk_size": a.chunk_size, "seed": a.seed})

    info = get("/api/model-info")
    if not info.get("loaded"):
        print("model not loaded; asking the server to load it", file=sys.stderr)
        post("/restart_server", {})
        while not get("/api/model-info").get("loaded"):
            time.sleep(1)
        info = get("/api/model-info")
    print(f"model: {info.get('class_name')} on {info.get('device')}  "
          f"fast_path: {info.get('fast_path', 'n/a')}  watermark: {info.get('watermark', 'n/a')}")

    if a.script:
        with open(a.script, encoding="utf-8") as f:
            turns = [ln.strip().split("|", 1) for ln in f if "|" in ln]
        script = [(v.strip(), t.strip()) for v, t in turns]
    else:
        script = [(voices[i % len(voices)], t) for i, t in PODCAST]

    for text in LINES[:2]:
        speak(text, voices[0])  # warm-up

    if a.out:
        os.makedirs(a.out, exist_ok=True)
    record = {"label": a.label, "time": datetime.datetime.now().isoformat(timespec="seconds"),
              "model": info.get("class_name"), "fast_path": info.get("fast_path"),
              "watermark": info.get("watermark")}

    if not a.skip_lines:
        total_wall = total_audio = 0.0
        print("\nlines (/v1/audio/speech)\nline  best_s  mean_s  audio_s   rtf")
        for i, text in enumerate(LINES, 1):
            walls = []
            for rep in range(a.reps):
                wall, audio, data = speak(text, voices[0])
                walls.append(wall)
                if rep == 0 and a.out:
                    with open(os.path.join(a.out, f"line{i}.wav"), "wb") as f:
                        f.write(data)
            mean = sum(walls) / len(walls)
            total_wall += mean
            total_audio += audio
            print(f"{i:>4}  {min(walls):6.2f}  {mean:6.2f}  {audio:7.2f}  {mean / audio:4.2f}")
        print(f" all          {total_wall:6.2f}  {total_audio:7.2f}  {total_wall / total_audio:4.2f}")
        record["lines"] = {"wall_s": round(total_wall, 3), "audio_s": round(total_audio, 3),
                           "rtf": round(total_wall / total_audio, 4)}

    if not a.skip_podcast:
        total_wall = total_audio = 0.0
        print(f"\npodcast (/tts, split_text, chunk_size {a.chunk_size}, {len(script)} turns)")
        print("turn  voice              wall_s  audio_s   rtf")
        for i, (voice, text) in enumerate(script, 1):
            wall, audio, data = tts(text, voice)
            total_wall += wall
            total_audio += audio
            if a.out:
                with open(os.path.join(a.out, f"turn{i:02d}.wav"), "wb") as f:
                    f.write(data)
            print(f"{i:>4}  {voice[:16]:16}  {wall:7.2f}  {audio:7.2f}  {wall / audio:4.2f}")
        print(f" all  {'':16}  {total_wall:7.2f}  {total_audio:7.2f}  {total_wall / total_audio:4.2f}")
        record["podcast"] = {"turns": len(script), "wall_s": round(total_wall, 3),
                             "audio_s": round(total_audio, 3),
                             "rtf": round(total_wall / total_audio, 4)}

    if a.json:
        with open(a.json, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
