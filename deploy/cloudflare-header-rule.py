"""Check or install the hostname-specific Audiobookshelf header transformation."""
import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.cloudflare.com/client/v4"
PHASE = "http_request_late_transform"
REFERENCE = "audiobookshelf_client_ip"


def build_rule(host):
    return {
        "ref": REFERENCE,
        "description": "Audiobookshelf client IP header normalization",
        "expression": f'(http.host eq "{host}")',
        "action": "rewrite",
        "action_parameters": {"headers": {
            name: {"operation": "remove"} for name in (
                "x-forwarded-for", "x-client-ip", "fastly-client-ip", "true-client-ip",
                "x-real-ip", "x-cluster-client-ip", "x-forwarded", "forwarded-for", "forwarded",
            )
        }},
        "enabled": True,
    }


def request(token, method, url, payload=None):
    req = urllib.request.Request(
        API + url, method=method, headers={"Authorization": f"Bearer {token}",
                                           "Content-Type": "application/json"},
        data=json.dumps(payload).encode() if payload is not None else None,
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        body = json.load(response)
    if not body["success"]:
        raise RuntimeError("Cloudflare API çağrısı başarısız")
    return body["result"]


def ensure_rule(token, zone, rule, apply):
    base = f"/zones/{zone}/rulesets"
    try:
        ruleset = request(token, "GET", base + f"/phases/{PHASE}/entrypoint")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        ruleset = None
    rules = ruleset.get("rules", []) if ruleset else []
    current = [rule for rule in rules if rule.get("ref") == REFERENCE]
    if current:
        if len(current) != 1 or any(current[0].get(key) != rule[key] for key in (
                "expression", "action", "action_parameters", "enabled")):
            raise RuntimeError("Mevcut Audiobookshelf başlık kuralı beklenen ayardan farklı")
        print("Audiobookshelf başlık kuralı doğrulandı")
        return True
    if not apply:
        print("Audiobookshelf başlık kuralı eksik")
        return False
    if ruleset:
        request(token, "POST", base + f'/{ruleset["id"]}/rules', rule)
    else:
        request(token, "POST", base, {"name": "Request header transforms", "kind": "zone",
                                      "phase": PHASE, "rules": [rule]})
    return ensure_rule(token, zone, rule, False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--token-file", type=Path,
                        default=Path.home() / ".config/secrets/cloudflare-transform-api-token")
    parser.add_argument("--zone", required=True)
    parser.add_argument("--host", required=True, help="Audiobookshelf hostname, e.g. audiobookshelf.example.com")
    args = parser.parse_args()
    token = args.token_file.read_text().strip()
    try:
        if not ensure_rule(token, args.zone, build_rule(args.host), args.apply):
            raise SystemExit(1)
    except urllib.error.HTTPError as exc:
        details = json.load(exc)
        raise SystemExit(f'Cloudflare HTTP {exc.code}: {details.get("errors")}')


if __name__ == "__main__":
    main()
