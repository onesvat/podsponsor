"""Repair the Audiobookshelf state that makes podcast scans create duplicate episodes.

When an episode file is rewritten in place, Audiobookshelf can list the same file twice in the
item's libraryFiles, and a later scan then adds a feedless episode for a file that an RSS episode
already uses. Deleting such an episode through the API also drops the shared libraryFiles entry,
so the next scan recreates it. This script therefore works on the database while the container
is stopped: it keeps one libraryFiles entry per file and removes feedless episodes whose audio
path belongs to an RSS episode of the same podcast (moving their listening progress across).
Without --apply it only reports.

    python3 deploy/abs_repair_library_files.py \
        --database /path/to/audiobookshelf/config/absdatabase.sqlite \
        --backup-dir /path/to/.podsponsor-trash --container audiobookshelf --apply
"""
import argparse
import json
import sqlite3
import subprocess
import time
from pathlib import Path


def plan(db):
    files, episodes = [], []
    for item_id, media_id, raw in db.execute(
            "SELECT id, mediaId, libraryFiles FROM libraryItems WHERE mediaType='podcast'"):
        entries, seen, unique = json.loads(raw or "[]"), set(), []
        for entry in entries:
            key = (str(entry.get("ino")), (entry.get("metadata") or {}).get("path"))
            if key not in seen:
                seen.add(key)
                unique.append(entry)
        if len(unique) != len(entries):
            files.append((item_id, unique, len(entries) - len(unique)))
        rows = db.execute("""
            SELECT id, title, enclosureURL IS NOT NULL AND enclosureURL <> '' AS rss,
                   json_extract(audioFile, '$.metadata.path') AS path
            FROM podcastEpisodes WHERE podcastId=?""", (media_id,)).fetchall()
        fed = {row[3]: row[0] for row in rows if row[2]}
        episodes += [(row[0], row[1], fed[row[3]], media_id) for row in rows if not row[2] and row[3] in fed]
    return files, episodes


def apply(db, files, episodes):
    with db:
        for item_id, unique, _ in files:
            db.execute("UPDATE libraryItems SET libraryFiles=? WHERE id=?", (json.dumps(unique), item_id))
        for episode_id, _, keep_id, _ in episodes:
            db.execute("""
                UPDATE mediaProgresses SET mediaItemId=? WHERE mediaItemId=? AND userId NOT IN
                    (SELECT userId FROM mediaProgresses WHERE mediaItemId=?)""", (keep_id, episode_id, keep_id))
            for table in ("mediaProgresses", "playlistMediaItems", "mediaItemShares"):
                db.execute(f"DELETE FROM {table} WHERE mediaItemId=?", (episode_id,))
            db.execute("DELETE FROM podcastEpisodes WHERE id=?", (episode_id,))
        for media_id in {episode[3] for episode in episodes}:
            db.execute("UPDATE podcasts SET numEpisodes=(SELECT COUNT(*) FROM podcastEpisodes WHERE podcastId=?) "
                       "WHERE id=?", (media_id, media_id))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--backup-dir", required=True, type=Path)
    parser.add_argument("--container", default="audiobookshelf")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    database = args.database.expanduser()
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        files, episodes = plan(db)
    for item_id, _, extra in files:
        print(f"libraryFiles {item_id}: {extra} fazla girdi")
    for episode_id, title, keep_id, _ in episodes:
        print(f"bölüm kaldırılacak: {title} | {episode_id} (aynı dosya: {keep_id})")
    if not args.apply or not (files or episodes):
        return
    subprocess.run(["docker", "stop", args.container], check=True, capture_output=True)
    try:
        backup = args.backup_dir.expanduser() / f"absdatabase-{time.strftime('%Y%m%d-%H%M%S')}.sqlite"
        backup.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(database) as db:
            db.execute("VACUUM INTO ?", (str(backup),))
            files, episodes = plan(db)
            apply(db, files, episodes)
        print(f"yedek: {backup}; {len(files)} öğe, {len(episodes)} bölüm düzeltildi")
    finally:
        subprocess.run(["docker", "start", args.container], check=True, capture_output=True)


if __name__ == "__main__":
    main()
