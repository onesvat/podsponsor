"""Compare LLMs on one episode through PodSponsor's own analyze() call.

Each model runs the two production paths: the single ads + summary call used for new
episodes, and the summary-only call used for episodes that were already cut. The model must
already be available on the given OpenAI-compatible endpoint.

    PYTHONPATH=. uv run python deploy/llm_bench.py --episode SIDECAR.json --title TITLE \
        --truth 0,41 --model MODEL --base-url http://127.0.0.1:1234/v1 --out results/model.json
"""
import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

from podsponsor_media import analyze, clean_transcript


class GpuEnergy:
    """Integrates NVIDIA power draw while a block runs; None when nvidia-smi is missing."""

    def __init__(self):
        self.joules, self.available, self._stop = 0.0, True, threading.Event()

    def _sample(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            return sum(float(line) for line in out.split())
        except (OSError, ValueError, subprocess.SubprocessError):
            self.available = False
            return 0.0

    def _run(self):
        last = time.monotonic()
        while not self._stop.wait(0.5):
            watts, now = self._sample(), time.monotonic()
            self.joules += watts * (now - last)
            last = now

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    @property
    def watt_hours(self):
        return round(self.joules / 3600, 3) if self.available else None


def run(name, providers, title, description, segments, duration, truth, language):
    try:
        with GpuEnergy() as energy:
            started = time.monotonic()
            if name == "combined":
                cuts, summary, stats = analyze(providers, title, description, segments, find_ads=True,
                                               summarize=True, duration=duration, min_ad_duration=8.0,
                                               language=language)
            else:
                ads = [(segments[i]["start"], segments[i]["end"]) for i in truth]
                cuts, summary, stats = analyze(providers, title, description, clean_transcript(segments, ads),
                                               find_ads=False, summarize=True, language=language)
        return {"cuts": cuts, "summary": summary, "stats": stats, "wall_seconds": round(time.monotonic() - started, 1),
                "gpu_wh": energy.watt_hours}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", required=True, type=Path, help="PodSponsor sidecar with original_segments")
    parser.add_argument("--title", required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--truth", required=True, help="Comma-separated segment indices that are ads")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", required=True, help="Model name on --base-url")
    parser.add_argument("--language", default="English", help="Summary language")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--api-key-file")
    parser.add_argument("--routing", type=json.loads, help="OpenRouter provider routing as JSON")
    parser.add_argument("--extra-body", type=json.loads, help="Extra request fields as JSON")
    args = parser.parse_args()

    sidecar = json.loads(args.episode.read_text())
    segments = sidecar.get("original_segments") or sidecar["segments"]
    duration = segments[-1]["end"]
    truth = [int(index) for index in args.truth.split(",") if index]
    provider = {"base_url": args.base_url, "model": args.model, "timeout_seconds": 1800,
                "max_retries": 0}
    for key, value in (("api_key_file", args.api_key_file), ("provider_routing", args.routing),
                       ("extra_body", args.extra_body)):
        if value:
            provider[key] = value

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"model": args.model, "truth": truth}
    for name in ("combined", "summary_only"):
        result[name] = run(name, [provider], args.title, args.description, segments, duration, truth, args.language)
        outcome = result[name]
        print(args.out.stem, name, outcome.get("wall_seconds"), outcome.get("cuts"), outcome.get("error", ""),
              flush=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
