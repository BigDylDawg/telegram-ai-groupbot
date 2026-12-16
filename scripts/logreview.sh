#!/usr/bin/env bash
# Summarise the running bot's logs.
#
#   scripts/logreview.sh [since]     e.g. 30m, 24h, 7d, 2026-09-15. Default 24h.

set -euo pipefail

SINCE="${1:-24h}"
CONTAINER="${CONTAINER:-gptbot}"

# Docker takes a Go duration (30m, 24h, 1h30m) or a timestamp, and has no day
# unit. Days are the natural span for a review, so `7d` becomes hours here
# rather than being rejected. 10# keeps a leading zero from reading as octal.
docker_since="$SINCE"
if [[ "$SINCE" =~ ^([0-9]+)d$ ]]; then
  docker_since="$(( 10#${BASH_REMATCH[1]} * 24 ))h"
fi

# Tested in the `if` rather than assigned bare. Under `set -e` a failing
# command substitution ends the script on the spot, so a duration Docker
# rejected once produced no output at all, which is easy to misread as a
# review that found nothing.
if ! logs="$(docker compose logs --no-log-prefix --since "$docker_since" "$CONTAINER" 2>&1)"; then
  echo "Could not read logs for --since $SINCE:" >&2
  sed 's/^/  /' <<<"$logs" >&2
  echo "Use a duration such as 30m, 24h or 7d, or a date such as 2026-09-15." >&2
  exit 2
fi
if [[ -z "$logs" ]]; then
  echo "No logs since $SINCE."
  exit 0
fi

# Every grep pipeline below ends in `|| true`: with `set -o pipefail` a grep
# that matches nothing fails the whole substitution, and the script would die
# on a clean log rather than print the "none" it exists to print.
#
# Counts a structlog event by name. Anchored on the space-padded level field
# that precedes it, so `rate_limited` cannot also match `stream_rate_limited`.
# An earlier version counted loose substrings and reported the bot itself as a
# denied user, which is worse than reporting nothing.
count() { grep -cE "\]  *$1( |\$)" <<<"$logs" || true; }

# All lines for one event, for pulling fields out of.
lines_for() { grep -E "\]  *$1( |\$)" <<<"$logs" || true; }

# The container's json-file log dies with the container, so a redeploy resets
# it. Asking for 24h and being shown six minutes is how an investigation ends
# up reasoning from a sample it thinks is a day long.
#
# grep -m1, not `| head -1`. head exits after one line and grep dies of SIGPIPE
# writing the rest, which pipefail turns into exit 141 and set -e into the end
# of the script. Once the log outgrew a pipe buffer the review printed nothing
# at all, exit 141, which reads like a clean week rather than a broken tool.
first="$(grep -m1 -oE '^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}' <<<"$logs" || true)"
last="$(grep -oE '^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}' <<<"$logs" | tail -1 || true)"
echo "=== GPTBot, asked for $SINCE, logs actually cover $first -> $last ==="
echo
echo "Traffic"
printf '  messages received : %s\n' "$(count 'chat_message')"
printf '  replies sent      : %s\n' "$(count 'replied')"
printf '  attachments read  : %s\n' "$(count 'attachment_read')"
echo
echo "Health"
printf '  restarts          : %s\n' "$(count 'bot_ready')"
printf '  unhandled errors  : %s\n' "$(count 'unhandled_exception')"
# Telegram's long poll failing, retried by the library with nothing lost.
# Counted apart so a nightly Bad Gateway cannot bury a real unhandled error.
printf '  telegram blips    : %s\n' "$(count 'telegram_network_error')"
printf '  completion failed : %s\n' "$(count 'completion_failed')"
# Replies whose usage never arrived: tokens estimated, cost unknown, and so
# invisible to the monthly budget.
printf '  cost unreported   : %s\n' "$(count 'usage_unreported')"
printf '  chain exhausted   : %s\n' \
  "$(( $(count 'chain_exhausted') + $(count 'stream_chain_exhausted') ))"
# A quota is not congestion: these do not clear on their own, so a nonzero
# count here means the bot was refusing traffic until a reset, not retrying.
printf '  quota exhausted   : %s\n' "$(count 'quota_exhausted')"
printf '  payment refused   : %s (nothing left to pay with: %s)\n' \
  "$(count 'payment_required')" "$(count 'chain_out_of_funds')"
printf '  group msgs ignored: %s\n' "$(count 'group_message_ignored')"
echo
echo "Pressure (expected on a free tier, watch the trend not the number)"
printf '  provider throttled: %s\n' \
  "$(( $(count 'stream_rate_limited') + $(count 'primary_rate_limited') ))"
printf '  fell back         : %s\n' "$(grep -c 'stage=fallback' <<<"$logs" || true)"
printf '  users throttled   : %s\n' "$(count 'rate_limited')"
echo
echo "Which models actually served"
served="$(lines_for 'replied' | grep -o 'served_by=[^ ]*' | sort | uniq -c | sort -rn || true)"
if [[ -n "$served" ]]; then sed 's/^/  /' <<<"$served"; else echo "  none"; fi
echo
echo "Prompt cache (lives 3 to 5 minutes, and with one provider)"
# Only a reply close behind the previous one in the same chat can reuse its
# cache, so those are split by whether the provider changed. Many misses on
# "changed" and few on "same" is routing; misses on both is the cache itself.
# structlog quotes a value with a space in it, so provider can be 'Google AI
# Studio' or a bare word, and lines from before provider was logged have none.
python3 -c '
import datetime as dt, re, sys
WINDOW = 300
replies = hits = cached = prompt = 0
bursts = {"same": [0, 0], "changed": [0, 0]}
last = {}
for line in sys.stdin:
    fields = {k: v.strip("\x27") for k, v in re.findall(r"(\w+)=(\x27[^\x27]*\x27|\S+)", line)}
    if fields.get("tokens_estimated") != "False":
        continue
    when = dt.datetime.fromisoformat(line[:26])
    got = int(fields.get("cached_tokens", 0))
    replies += 1
    hits += got > 0
    cached += got
    prompt += int(fields.get("prompt_tokens", 0))
    chat, provider = fields.get("chat_id"), fields.get("provider")
    previous = last.get(chat)
    if previous and provider and previous[1] and (when - previous[0]).total_seconds() < WINDOW:
        bucket = bursts["same" if provider == previous[1] else "changed"]
        bucket[0] += 1
        bucket[1] += got > 0
    last[chat] = (when, provider)
if not replies:
    print("  no measured replies")
    sys.exit()
print(f"  replies that reused any : {hits} of {replies}")
print(f"  prompt tokens cached    : {100 * cached / max(prompt, 1):.0f}%")
for name, (n, hit) in bursts.items():
    print(f"  within 5m, provider {name:7s}: {hit} of {n} hit")
if not any(n for n, _ in bursts.values()):
    print("  (no provider logged on consecutive replies yet: needs a build that logs it)")
' <<<"$(lines_for 'replied')"
echo
echo "Web search (the model asks, the bot searches; the fee is inside cost_usd)"
# "count of replies that searched, total searches", from the replied line.
searched="$(lines_for 'replied' | grep -oE 'web_searches=[0-9]+' \
  | awk -F= '$2 > 0 {n++; s += $2} END {printf "%d %d", n, s}' || true)"
searched="${searched:-0 0}"
printf '  searched replies  : %s\n' "${searched%% *}"
printf '  searches run      : %s\n' "${searched##* }"
# The search request itself failed: the model answered without results.
printf '  search failed     : %s\n' "$(count 'web_search_failed')"
# The tools were rejected on an attempt and taken off for the rest of that
# turn. Named web_search_dropped until pictures joined search on 2026-10-06.
printf '  tools dropped     : %s\n' "$(count 'tools_dropped')"
printf '  listing failed    : %s\n' "$(count 'tool_models_unavailable')"
echo
echo "Pictures (the model asks, the bot draws; the cost is in its own usage row)"
printf '  sent              : %s\n' "$(count 'image_sent')"
# The image model failed or refused: the model answered that it could not.
printf '  failed            : %s\n' "$(count 'image_failed')"
# Asked for past the day's cap or the budget, so nothing was drawn.
printf '  withheld          : %s\n' \
  "$(lines_for 'image_requested' | grep -cE 'withheld=(limit|budget)' || true)"
cost="$(lines_for 'image_sent' | grep -oE 'cost_usd=[0-9.]+' \
  | awk -F= '{s += $2} END {printf "%.4f", s}' || true)"
printf '  spent             : $%s\n' "${cost:-0.0000}"
echo
echo "Voices, retries and reminders"
# Which voice answered, off the replied line. persona=None is the default.
voices="$(lines_for 'replied' | grep -o 'persona=[^ ]*' | sort | uniq -c | sort -rn || true)"
if [[ -n "$voices" ]]; then sed 's/^/  /' <<<"$voices"; else echo "  no replies yet"; fi
# A field on the replied line rather than an event of its own, so it is counted
# on the line rather than with count().
printf '  replies retried   : %s\n' "$(grep -c 'retry=True' <<<"$logs" || true)"
printf '  reminders set     : %s\n' "$(count 'reminder_set')"
printf '  reminders sent    : %s\n' "$(count 'reminder_sent')"
# The model could not place a time, so nothing was stored and the user was told.
printf '  requests refused  : %s\n' "$(count 'reminder_refused')"
printf '  reminders cancelled: %s\n' "$(count 'reminder_cancelled')"
# Something was actually lost: the chat is gone, or the send kept failing for a
# day. The only line in this section that is a problem rather than traffic.
printf '  reminders dropped : %s\n' "$(count 'reminder_dropped')"
printf '  reading failed    : %s\n' "$(count 'reminder_parse_failed')"
echo
echo "Time to first content, by stage (elapsed_ms)"
python3 -c '
import re, sys
rows = [
    (re.search(r"stage=(\w+)", ln).group(1), int(re.search(r"elapsed_ms=(\d+)", ln).group(1)))
    for ln in sys.stdin
    if "stream_started" in ln and "elapsed_ms=" in ln and "stage=" in ln
]
if not rows:
    print("  no timed stages (is the build older than the elapsed_ms field?)")
def median(xs):
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2
for stage in sorted({s for s, _ in rows}):
    xs = sorted(v for s, v in rows if s == stage)
    # Percentiles over a handful of samples invent precision they do not have,
    # and an index-based p50 on two values just reports the larger one. Below
    # ten samples, print the values and let the reader judge.
    if len(xs) < 10:
        vals = ", ".join(f"{v/1000:.1f}s" for v in xs)
        print(f"  {stage:9s} n={len(xs):3d}  [{vals}]  (too few for percentiles)")
    else:
        p95 = xs[min(len(xs) - 1, int(len(xs) * 0.95))]
        print(f"  {stage:9s} n={len(xs):3d}  median={median(xs)/1000:6.1f}s  p95={p95/1000:6.1f}s  max={xs[-1]/1000:6.1f}s")
' <<<"$logs"
echo
echo "Empty completions (budget spent on reasoning, no content)"
empties="$(lines_for 'stream_empty')"
if [[ -n "$empties" ]]; then
  printf '  count: %s\n' "$(wc -l <<<"$empties")"
  # `|| true` for the SIGPIPE noted at `first=`: head leaves sort writing to a
  # closed pipe once there are enough empties to fill one.
  grep -oE 'elapsed_ms=[0-9]+' <<<"$empties" | sort -t= -k2 -rn | head -3 \
    | sed 's/^/  slowest: /' || true
else
  echo "  none"
fi
echo
echo "Rate limits: did the server tell us when to come back?"
rl="$(lines_for 'stream_rate_limited'; lines_for 'primary_rate_limited')"
if [[ -n "$rl" ]]; then
  printf '  total 429s        : %s\n' "$(wc -l <<<"$rl")"
  printf '  with retry_after  : %s\n' "$(grep -cv 'retry_after=None' <<<"$rl" || true)"
  printf '  with resets_in    : %s\n' "$(grep -cv 'resets_in=None' <<<"$rl" || true)"
  echo "  (both zero means we are always guessing the backoff, and a quota"
  echo "   wall can never be distinguished from brief congestion)"
else
  echo "  none"
fi
echo
echo "Providers a batch burned before answering (previous_errors)"
burned="$(grep -oE 'tried=\[[^]]+\]' <<<"$logs" | sort | uniq -c | sort -rn | head -5 || true)"
if [[ -n "$burned" ]]; then sed 's/^/  /' <<<"$burned"; else echo "  none reported"; fi
echo
echo "Access denied"
denied="$(lines_for 'access_denied' | grep -o 'username=[^ ]*' | sort | uniq -c | sort -rn | head -5 || true)"
if [[ -n "$denied" ]]; then sed 's/^/  /' <<<"$denied"; else echo "  none"; fi
echo
echo "Backups"
# Reported here because the failure mode is silence: twelve days once passed
# with no backup and nothing said so.
backup_dir="${BACKUP_DIR:-./backups}"
newest="$(ls -1t "$backup_dir"/gptbot-*.db.gz 2>/dev/null | head -1 || true)"
if [[ -z "$newest" ]]; then
  echo "  none in $backup_dir"
else
  age_hours=$(( ($(date +%s) - $(stat -c %Y "$newest")) / 3600 ))
  printf '  newest            : %s, %sh old\n' "$(basename "$newest")" "$age_hours"
  if (( age_hours > 36 )); then
    echo "  STALE: the daily job has not produced one, see $backup_dir/backup.log"
  fi
fi
if ! { crontab -l 2>/dev/null || true; } | grep -qF '# gptbot-backup'; then
  echo "  not scheduled: run make backup-schedule"
fi
echo
errors="$(grep -E 'Traceback|unhandled_exception' <<<"$logs" | tail -5 || true)"
if [[ -n "$errors" ]]; then
  echo "Recent errors"
  sed 's/^/  /' <<<"$errors"
fi
