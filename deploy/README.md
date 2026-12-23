# Running PodSponsor with Audiobookshelf

`podsponsor.service` checks Audiobookshelf every five minutes for downloaded episodes and reads the tags of each podcast. The tags decide what happens:

| Tag | Action |
| --- | --- |
| `podsponsor` | Cut ads and write a summary |
| `podsponsor-cut` | Cut ads only |
| `podsponsor-summary` | Write a summary only |

Log messages, status values and review reasons of the service are currently in Turkish.

## Setup

1. Clone the repository on the machine that can write to the podcast library. The unit file expects `~/Code/podsponsor`; edit its paths for another location.
2. Run `uv sync --locked --no-default-groups`. This installs only what the service needs; a plain `uv sync --locked` also installs WhisperX for the manual command.
3. Copy `config.example.yaml` to `~/.config/podsponsor/config.yaml` and edit the `llm` and `service` sections.
4. Create an Audiobookshelf API key with admin rights (needed for scans) and save it as `~/.config/podsponsor/audiobookshelf.token` with mode `0600`.

Notes on the settings:

- `service.whisper.url` is an OpenAI-compatible transcription server.
- `service.staging_dir` must be outside the library but on the same file system as the episodes.
- `service.ssh` is optional. It forwards local ports to another machine, such as one with a GPU, only while a job runs, so that machine can sleep the rest of the time.
- `llm.summary_language` sets the language of the summaries. Headings are available in English and Turkish; other languages get English headings.
- `api_key_file` reads a provider's key from a separate file. `podcast_ids` limits a provider to certain Audiobookshelf podcasts. `enabled: false` keeps a provider in the file without calling it.

### Local models

The service does not load models; the server has to do that when a request arrives. Long episodes can need about 40,000 tokens, so set the context length on the server accordingly. When the server cannot be reached, the job waits and is tried again.

`deploy/llm_bench.py` compares models on one episode, using the same calls as the service.

## Pilot

Look at the library without changing anything:

```bash
.venv/bin/python podsponsor_service.py --audit
```

Set `service.pilot_episode` to an Audiobookshelf episode id and keep `service.archive: false`. `--preview EPISODE` shows the proposed cuts for an existing transcript; servers reached through `service.ssh` must be reachable at that time. Then start the service:

```bash
install -m 644 deploy/podsponsor.service ~/.config/systemd/user/podsponsor.service
systemctl --user daemon-reload
systemctl --user enable --now podsponsor.service
journalctl --user -u podsponsor.service -f
```

After the audio changes, check playback, seeking and the new duration in Audiobookshelf, that the episode and its listening progress are still there, and that the description holds one summary. For a summary-only podcast, compare the SHA-256 of the audio file before and after.

To process the existing archive, remove `pilot_episode`, set `archive: true` and restart the service.

Fingerprints of confirmed ads and jingles can be added to the JSON file named in `service.acoustic_references`. Each entry has `name`, `kind` (`ad` or `jingle`), `duration` in seconds and `fingerprint`, the output of `podsponsor_media.fingerprint`. A jingle alone never causes a cut.

## Duplicate episodes

Audiobookshelf can store the same episode twice:

1. `GET /api/podcasts/<id>/checknew` finds new episodes **and downloads them**. Sending the same episodes to `POST /api/podcasts/<id>/download-episodes` downloads each one again with a `(uuid)` suffix. Use only `checknew`.
2. If an episode is deleted through the API without `hard=1`, the file stays on disk and the next scan adds it back as an episode without a feed.
3. A file rewritten in place can appear twice in the item's `libraryFiles`. A scan then creates a second, feedless episode for the same file, and re-reading the file's tags can remove the summary. Deleting that record through the API also removes the entry of the shared file, so the next scan creates it again.

The service does not process a feedless episode with the same title as a feed episode; it marks it for review. Two tools clean up. Both only report unless `--apply` is given, and the service must be stopped:

```bash
# Pairs with the same title: the feed episode stays. If an older cut removed clearly more audio from
# the other copy, that audio moves to the feed episode's file name. Files go to the trash folder.
PYTHONPATH=. .venv/bin/python deploy/dedupe_episodes.py --config ~/.config/podsponsor/config.yaml \
  --database /path/to/audiobookshelf/config/absdatabase.sqlite \
  --queue ~/.local/state/podsponsor/queue.sqlite --trash /path/to/.podsponsor-trash

# Double libraryFiles entries and feedless episodes that share a file with a feed episode.
# Stops the Audiobookshelf container for a moment and backs up its database.
python3 deploy/abs_repair_library_files.py \
  --database /path/to/audiobookshelf/config/absdatabase.sqlite \
  --backup-dir /path/to/.podsponsor-trash
```

## YouTube playlists

Playlists under `service.youtube.playlists` are downloaded as audio-only MP3 files into their folder in `library_roots`, every `interval_hours` (default 6). Downloads run in `staging_dir/youtube`; only finished files move to the podcast folder.

- Downloaded video ids are kept in `~/.local/state/podsponsor/youtube-archive.txt`, so deleted episodes are not fetched again.
- `language` asks YouTube for titles and descriptions in that language. Without it, YouTube decides.
- After a download the library is scanned and the listed `tags` are added to the podcast.

Run it once by hand with `.venv/bin/python podsponsor_service.py --sync-youtube`.

## Home Assistant

With `service.mqtt` set, the service publishes its status and creates `sensor.podsponsor_*` through MQTT discovery. `podsponsor-ha-automations.yaml` has two example automations: no status for 15 minutes, and a new episode waiting for 24 hours. Replace `notify.mobile_app_your_phone` with your own notification service.

## Behind a Cloudflare tunnel

Audiobookshelf limits login attempts by client address. `cloudflare-header-rule.py` checks the rule that removes client-supplied address headers for one hostname, and adds it with `--apply`; Cloudflare then sets `X-Forwarded-For` to the address it sees. Give the hostname with `--host` and the zone id with `--zone`. The API token needs the Zone Transform Rules Write permission. See the [Cloudflare documentation](https://developers.cloudflare.com/rules/transform/request-header-modification/).

## Undo

Stop the service with `systemctl --user disable --now podsponsor.service`. The original audio can be downloaded again from the feed. The state of running file replacements is in the SQLite queue, and summaries are kept in `~/.local/state/podsponsor/summaries`.
