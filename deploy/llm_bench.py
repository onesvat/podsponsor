"""Compare LLMs on one episode through PodSponsor's own analyze() call.

Each model runs the two production paths: the single ads + summary call used for new
episodes, and the summary-only call used for episodes that were already cut. A local
model is loaded with `local-ai` on an otherwise empty llama-server; afterwards its context
setting and the models that were loaded before come back.

    PYTHONPATH=. uv run python deploy/llm_bench.py --episode SIDECAR.json --title TITLE \
        --truth 0,41 --lms-model google/gemma-4-12b-qat --out results/gemma.json
"""
import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

from podsponsor_media import analyze, clean_transcript

LOCAL_AI = Path("~/.local/bin/local-ai").expanduser()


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


def local_ai(*args):
    return subprocess.run([str(LOCAL_AI), *args], capture_output=True, text=True, timeout=1800)


def local_models():
    """The configured llama-server models by id."""
    status = local_ai("status", "--json")
    if status.returncode:
        raise SystemExit("local-ai: " + status.stderr.strip())
    llm = json.loads(status.stdout)["llm"]
    if not llm["reachable"]:
        raise SystemExit("llama-server yanıt vermiyor")
    return {model["id"]: model for model in llm["models"]}


def restore(name, before):
    """Undo what the run changed: the saved context and the loaded models."""
    now = local_models()[name]
    commands = [("unload", name)] if now["state"] != "unloaded" else []
    if now["ctx"] != before[name]["ctx"]:
        commands.append(("set", name, "c", str(before[name]["ctx"])))
    commands += [("load", model["id"]) for model in before.values()
                 if model["state"] == "loaded" and not model["embeddings"]]
    for command in commands:
        done = local_ai("llm", *command)
        if done.returncode:
            print("geri alınamadı:", *command, done.stderr.strip(), flush=True)


def run(name, providers, title, description, segments, duration, truth):
    try:
        with GpuEnergy() as energy:
            started = time.monotonic()
            if name == "combined":
                cuts, summary, stats = analyze(providers, title, description, segments, find_ads=True,
                                               summarize=True, duration=duration, min_ad_duration=8.0)
            else:
                ads = [(segments[i]["start"], segments[i]["end"]) for i in truth]
                cuts, summary, stats = analyze(providers, title, description, clean_transcript(segments, ads),
                                               find_ads=False, summarize=True)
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
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--lms-model", help="Full llama-server model id; loaded and unloaded around the run")
    model.add_argument("--model", help="Model name on --base-url")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--api-key-file")
    parser.add_argument("--routing", type=json.loads, help="OpenRouter provider routing as JSON")
    parser.add_argument("--extra-body", type=json.loads, help="Extra request fields as JSON")
    parser.add_argument("--context", type=int, help="Context for this run; default: the model's own setting")
    args = parser.parse_args()

    sidecar = json.loads(args.episode.read_text())
    segments = sidecar.get("original_segments") or sidecar["segments"]
    duration = segments[-1]["end"]
    truth = [int(index) for index in args.truth.split(",") if index]
    provider = {"base_url": args.base_url, "model": args.model or args.lms_model, "timeout_seconds": 1800,
                "max_retries": 0}
    for key, value in (("api_key_file", args.api_key_file), ("provider_routing", args.routing),
                       ("extra_body", args.extra_body)):
        if value:
            provider[key] = value

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"model": args.lms_model or args.model, "truth": truth}
    before = local_models() if args.lms_model else {}
    if args.lms_model and args.lms_model not in before:
        parser.error(f"unknown model {args.lms_model}; available: {', '.join(before)}")
    try:
        if args.lms_model:
            local_ai("llm", "unload", "--all")
            started = time.monotonic()
            context = ["--context", str(args.context)] if args.context else []
            loaded = local_ai("llm", "load", args.lms_model, *context)
            result["load_seconds"] = round(time.monotonic() - started, 1)
            if loaded.returncode:
                result["error"] = "yüklenemedi: " + (loaded.stderr or loaded.stdout)[-400:]
                print(result["error"])
                return
            result["context"] = local_models()[args.lms_model]["ctx"]
            result["vram_mib"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True).stdout.strip()
        for name in ("combined", "summary_only"):
            result[name] = run(name, [provider], args.title, args.description, segments, duration, truth)
            outcome = result[name]
            print(args.out.stem, name, outcome.get("wall_seconds"), outcome.get("cuts"), outcome.get("error", ""),
                  flush=True)
    finally:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
        if args.lms_model:
            restore(args.lms_model, before)


if __name__ == "__main__":
    main()
