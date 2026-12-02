"""Remove feedless duplicate episodes from Audiobookshelf podcasts.

A pair is removed only when one podcast holds two episodes with the same title (ignoring the
"✂" mark), exactly one of them carries the RSS guid and enclosure URL, and their durations agree.
The RSS episode is kept, so Audiobookshelf keeps recognising the feed item and does not offer
it for download again. The other episode leaves Audiobookshelf through the API and its PodSponsor
jobs are dropped. When the old PodSponsor cut clearly more from the RSS copy than from the other
one, the other copy's audio and sidecars take the RSS copy's file names, so the better audio stays.
Replaced files move to a trash folder outside the library instead of being deleted. Listening
progress moves to the kept episode when it has none.
Without --apply the script only reports. Stop the PodSponsor service before applying.

    PYTHONPATH=. .venv/bin/python deploy/dedupe_episodes.py --config ~/.config/podsponsor/config.yaml \
        --database /path/to/audiobookshelf/config/absdatabase.sqlite \
        --queue ~/.local/state/podsponsor/queue.sqlite --trash /path/to/.podsponsor-trash --apply
"""
import argparse
import json
import os
import shutil
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from podsponsor import PodsponsorConfig
from podsponsor_abs import Audiobookshelf, title_key


def has_feed(episode):
    return bool(episode.guid and episode.url)


def duplicate_pairs(episodes):
    groups = defaultdict(list)
    for episode in episodes:
        groups[title_key(episode.title)].append(episode)
    pairs, skipped = [], []
    for group in groups.values():
        if len(group) < 2:
            continue
        fed = [episode for episode in group if has_feed(episode)]
        if len(group) != 2 or len(fed) != 1:
            skipped.append((group, "RSS'li tek kayıt yok ya da ikiden fazla kayıt var"))
            continue
        keep, drop = fed[0], next(episode for episode in group if episode is not fed[0])
        if keep.path == drop.path:
            skipped.append((group, "iki kayıt aynı dosyayı gösteriyor"))
        elif not (close(keep.duration, drop.duration) or close(original_length(keep), original_length(drop))):
            skipped.append((group, f"süreler uyuşmuyor ({keep.duration:.0f} / {drop.duration:.0f} sn)"))
        else:
            pairs.append((keep, drop))
    return pairs, skipped


def close(first, second):
    return abs(first - second) <= max(300, 0.15 * max(first, second))


def original_length(episode):
    """Duration before the old PodSponsor cut; feeds with dynamic ads still differ a little."""
    return episode.duration + removed_seconds(episode.path)


def sidecars(path):
    prefix = path.stem + "."
    return sorted(file for file in path.parent.iterdir() if file.is_file() and file.name.startswith(prefix))


def removed_seconds(path):
    sidecar = path.with_suffix(".podsponsor.json")
    try:
        blocks = json.loads(sidecar.read_text()).get("ad_blocks") or []
    except (OSError, ValueError):
        return 0.0
    return sum(block.get("end", 0) - block.get("start", 0) for block in blocks if isinstance(block, dict))


def references(database, episode_id):
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        progress = db.execute("SELECT * FROM mediaProgresses WHERE mediaItemId=?", (episode_id,)).fetchall()
        playlist = db.execute("SELECT 1 FROM playlistMediaItems WHERE mediaItemId=? LIMIT 1", (episode_id,)).fetchone()
    return [dict(row) for row in progress], bool(playlist)


def move_progress(api, me, database, keep, rows):
    if not rows:
        return True
    if len(rows) != 1 or rows[0]["userId"] != me:
        return False
    existing, _ = references(database, keep.id)
    if any(row["userId"] == me for row in existing):
        return True
    row = rows[0]
    api.request("PATCH", f"/api/me/progress/{keep.podcast}/{keep.id}", json={
        "currentTime": row["currentTime"], "duration": keep.duration or row["duration"],
        "isFinished": bool(row["isFinished"])})
    return True


def drop_jobs(queue, episode):
    with sqlite3.connect(queue) as db:
        jobs = [row[0] for row in db.execute("SELECT id FROM jobs WHERE podcast=? AND episode=?",
                                             (episode.podcast, episode.id))]
        for job in jobs:
            db.execute("DELETE FROM aliases WHERE job=?", (job,))
            db.execute("DELETE FROM jobs WHERE id=?", (job,))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--database", required=True, type=Path, help="Audiobookshelf absdatabase.sqlite")
    parser.add_argument("--queue", type=Path, help="PodSponsor queue.sqlite whose jobs are dropped")
    parser.add_argument("--trash", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    settings = PodsponsorConfig(args.config).data["service"]
    roots = [Path(root).expanduser().resolve() for root in settings["library_roots"]]
    trash = args.trash.expanduser().resolve() / time.strftime("%Y%m%d-%H%M%S")
    if any(trash.is_relative_to(root) for root in roots):
        raise SystemExit("Çöp klasörü kütüphanenin dışında olmalı")
    api = Audiobookshelf(settings["audiobookshelf"])
    database = args.database.expanduser().resolve()
    try:
        me = api.get("/api/me")["id"]
        kept = []
        for item in api.podcasts():
            pairs, skipped = duplicate_pairs(list(api.episodes(item)))
            title = item["media"]["metadata"]["title"]
            for group, reason in skipped:
                print(f"ATLANDI {title}: {group[0].title} ({reason})")
            for keep, drop in pairs:
                progress, playlist = references(database, drop.id)
                files = sidecars(drop.path)
                lost = removed_seconds(keep.path), removed_seconds(drop.path)
                # The RSS copy lost clearly more audio to the old cutter: keep the other copy's sound.
                swap = keep.duration < drop.duration - 60 and lost[0] > lost[1]
                print(f"{title} | {drop.title} | tut {keep.id} | kaldır {drop.id} | "
                      f"{len(files)} dosya | kesilen {lost[0]:.0f}/{lost[1]:.0f} sn"
                      f"{' | SES DEĞİŞİR' if swap else ''}"
                      f"{' | ilerleme' if progress else ''}{' | çalma listesi' if playlist else ''}")
                if not args.apply:
                    continue
                if playlist or not move_progress(api, me, database, keep, progress):
                    print("  ATLANDI: çalma listesi ya da başka kullanıcının ilerlemesi var")
                    continue
                api.request("DELETE", f"/api/podcasts/{drop.podcast}/episode/{drop.id}")
                target = trash / drop.path.parent.name
                target.mkdir(parents=True, exist_ok=True)
                if swap:
                    for file in sidecars(keep.path):
                        shutil.move(file, target / file.name)
                    for file in files:
                        os.replace(file, keep.path.with_name(keep.path.stem + file.name[len(drop.path.stem):]))
                else:
                    for file in files:
                        shutil.move(file, target / file.name)
                kept.append(keep)
                jobs = drop_jobs(args.queue, drop) if args.queue else []
                print(f"  kaldırıldı; dosyalar {target}; silinen işler {jobs}")
        if args.apply:
            for item in api.podcasts():
                api.scan(item["id"])
                current = list(api.episodes(api.item(item["id"])))
                left, _ = duplicate_pairs(current)
                missing = ({ep.id for ep in kept if ep.podcast == item["id"]}
                           - {ep.id for ep in current if has_feed(ep)})
                if missing:
                    raise RuntimeError(f"Tutulan RSS kayıtları kayboldu: {sorted(missing)}")
                if left:
                    raise RuntimeError(f"Tarama sonrasında kopya kaldı: {[drop.title for _, drop in left]}")
    finally:
        api.client.close()


if __name__ == "__main__":
    main()
