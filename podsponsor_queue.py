"""Persistent episode identities and work checkpoints."""
import json
import sqlite3
import time


class Queue:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY, podcast TEXT NOT NULL, episode TEXT NOT NULL,
                title TEXT NOT NULL, path TEXT NOT NULL, rss_missing INTEGER NOT NULL,
                archive INTEGER NOT NULL, discovered REAL NOT NULL,
                published REAL NOT NULL DEFAULT 0,
                want_cut INTEGER NOT NULL DEFAULT 0, want_summary INTEGER NOT NULL DEFAULT 0,
                cut_done INTEGER NOT NULL DEFAULT 0, summary_done INTEGER NOT NULL DEFAULT 0,
                wake REAL NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT '',
                errors INTEGER NOT NULL DEFAULT 0,
                review TEXT NOT NULL DEFAULT '', checkpoint TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS aliases (
                podcast TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL,
                job INTEGER NOT NULL REFERENCES jobs(id),
                PRIMARY KEY (podcast, kind, value, job)
            );
            CREATE INDEX IF NOT EXISTS jobs_path ON jobs(podcast, path);
            CREATE INDEX IF NOT EXISTS aliases_job ON aliases(job);
        """)
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(jobs)")}
        with self.db:
            if "errors" not in columns:
                self.db.execute("ALTER TABLE jobs ADD COLUMN errors INTEGER NOT NULL DEFAULT 0")
            if "published" not in columns:
                self.db.execute("ALTER TABLE jobs ADD COLUMN published REAL NOT NULL DEFAULT 0")
            self.db.execute("INSERT OR IGNORE INTO meta VALUES ('baseline', ?)", (str(time.time()),))

    def close(self):
        self.db.close()

    def meta(self, key, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key, value):
        self.db.execute("INSERT INTO meta VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (key, value))

    def candidates(self, episode):
        jobs = set()
        for key, value in episode.aliases.items():
            rows = self.db.execute("SELECT job FROM aliases WHERE podcast=? AND kind=? AND value=?",
                                   (episode.podcast, key, value))
            jobs.update(row["job"] for row in rows)
        rows = self.db.execute("SELECT id FROM jobs WHERE podcast=? AND path=? AND (rss_missing OR ?)",
                               (episode.podcast, str(episode.path), not (episode.guid and episode.url)))
        jobs.update(row["id"] for row in rows)
        return jobs

    def observe(self, snapshot):
        baseline = float(self.meta("baseline"))
        now = time.time()
        with self.db:
            self.db.execute("UPDATE jobs SET want_cut=0, want_summary=0 WHERE want_cut OR want_summary")
            self.db.execute("UPDATE jobs SET review='' WHERE review LIKE 'Yinelenen kayıt:%'")
            for episodes, cut, summary in snapshot:
                if not (cut or summary):
                    continue
                groups = identity_groups(episodes)
                observed = {}
                for group in groups:
                    jobs = set().union(*(self.candidates(ep) for ep in group))
                    episode = min(group, key=lambda ep: (ep.added, ep.id))
                    if not jobs:
                        job = self.db.execute("""
                            INSERT INTO jobs(podcast, episode, title, path, rss_missing, archive, discovered, published)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """, (episode.podcast, episode.id, episode.title, str(episode.path),
                                  not (episode.guid and episode.url), episode.added < baseline,
                                  min(now, max(baseline, episode.added)),
                                  episode.published or episode.added)).lastrowid
                        jobs.add(job)
                    for job in jobs:
                        current = observed.setdefault(job, {})
                        current.update({ep.id: ep for ep in group})
                    if len(jobs) == 1:
                        self.db.executemany("INSERT OR IGNORE INTO aliases VALUES (?, ?, ?, ?)", [
                            (ep.podcast, key, value, job)
                            for job in jobs for ep in group for key, value in ep.aliases.items()
                        ])
                    else:
                        # Several journals already exist. Preserve them until a human resolves the identity.
                        for job in jobs:
                            observed[job][None] = episode
                for job, group in observed.items():
                    duplicates = len(group) > 1
                    episode = min(group.values(), key=lambda ep: (ep.added, ep.id))
                    if duplicates:
                        titles = " / ".join(dict.fromkeys(ep.title for ep in group.values()))
                        self.db.execute("UPDATE jobs SET review=?, want_cut=?, want_summary=? WHERE id=?",
                                        (f"Yinelenen kayıt: {titles}", cut, summary, job))
                    else:
                        self.db.execute("""
                            UPDATE jobs SET episode=?, title=?, path=?, rss_missing=?, published=?,
                                want_cut=?, want_summary=?
                            WHERE id=?
                            """, (episode.id, episode.title, str(episode.path), not (episode.guid and episode.url),
                                  episode.published or episode.added, cut, summary, job))
            self.set_meta("last_poll", str(now))
            self.set_meta("poll_error", "")

    def pending(self, archive, pilot=None):
        return self.db.execute("""
            SELECT * FROM jobs
            WHERE review='' AND wake<=? AND (archive=0 OR ? OR ? IS NOT NULL)
              AND (? IS NULL OR episode=?)
              AND (json_type(checkpoint, '$.swap') IS NOT NULL OR json_type(checkpoint, '$.scan') IS NOT NULL
                   OR (want_cut AND NOT cut_done) OR (want_summary AND NOT summary_done))
            ORDER BY archive, published DESC, discovered DESC, id DESC LIMIT 1
            """, (time.time(), archive, pilot, pilot, pilot)).fetchone()

    def checkpoint(self, job, payload, *, cut_done=None, summary_done=None, complete=None):
        with self.db:
            self.db.execute("""
                UPDATE jobs SET checkpoint=?, cut_done=coalesce(?, cut_done),
                    summary_done=coalesce(?, summary_done), wake=0, status='', errors=0 WHERE id=?
                """, (json.dumps(payload, ensure_ascii=False), cut_done, summary_done, job))
            if complete is not None:
                self.set_meta("last_completed", complete)

    def retry(self, target):
        with self.db:
            if target == "all":
                cursor = self.db.execute(
                    "UPDATE jobs SET review='', status='', wake=0, errors=0 WHERE review<>'' OR status='error'"
                )
            else:
                job_id = int(target)
                cursor = self.db.execute(
                    "UPDATE jobs SET review='', status='', wake=0, errors=0 WHERE id=?",
                    (job_id,),
                )
                if cursor.rowcount == 0:
                    raise ValueError(f"İş bulunamadı: {job_id}")
            self.set_meta("worker_error", "")
        return cursor.rowcount

    def status(self, active, archive, pilot=None, in_window=True):
        now = time.time()
        pending = self.db.execute("""
            SELECT COUNT(*), MIN(CASE WHEN NOT archive THEN discovered END),
                   MAX(CASE WHEN (? OR NOT archive OR ? IS NOT NULL) AND (? IS NULL OR episode=?)
                       THEN status ELSE '' END)
            FROM jobs WHERE (want_cut AND NOT cut_done) OR (want_summary AND NOT summary_done)
                OR json_type(checkpoint, '$.swap') IS NOT NULL OR json_type(checkpoint, '$.scan') IS NOT NULL
            """, (archive, pilot, pilot, pilot)).fetchone()
        reviews = self.db.execute("""
            SELECT title, review FROM jobs WHERE review<>'' AND (want_cut OR want_summary)
            ORDER BY archive, published DESC, discovered DESC, id DESC
            """).fetchall()
        error = self.meta("poll_error") or self.meta("worker_error") or ""
        state = "Hata" if error else "Kuyruk boş"
        if active:
            state = "İşleniyor"
        elif reviews:
            state = "Hata"
        elif not error and not in_window and pending[0]:
            state = "Kuyruk bekletiliyor"
        elif not error and pending[2] == "whisper":
            state = "Whisper bekleniyor"
        elif not error and pending[2] == "llm":
            state = "LLM bekleniyor"
        elif not error and in_window and self.pending(archive, pilot):
            state = "Kuyrukta"
        elif not error and pending[0]:
            state = "Kuyruk bekletiliyor"
        return {"state": state, "last_poll": float(self.meta("last_poll", "0")),
                "last_completed": self.meta("last_completed", ""), "pending": pending[0],
                "oldest_new_seconds": max(0, int(now - pending[1])) if pending[1] is not None else 0,
                "review_count": len(reviews), "reviews": [dict(row) for row in reviews],
                "last_error": error or (reviews[0]["review"] if reviews else self.meta("last_error", "")),
                "reported_at": int(now)}


def identity_groups(episodes):
    groups = []
    for episode in episodes:
        matching = [group for group in groups if any(episode.matches(existing) for existing in group)]
        if matching:
            for group in matching:
                groups.remove(group)
        groups.append([episode, *(existing for group in matching for existing in group)])
    return groups
