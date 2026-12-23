#!/usr/bin/env bash
# Start a built Twin core image as Cloud Run would, with no network: CI's proof that the search model is inside it
# (ci.yml job `image`, and measure-image.yml for a real model). An invented Owner (core/config/owners/) names the model,
# every secret is a dummy. Waits for /healthz, reads the `service_started` event and prints the container's peak memory.
#
#   IMAGE, EMBED_MODEL, EMBED_REVISION   the image and the model it was built with
#   MEASURE=1                            also embed one text in the server's own process before it serves, and empty the
#                                        machine's file cache first (needs sudo): Linux charges a file's memory to whoever
#                                        read it first, which was the image build, so weights used straight from their file
#                                        would be missing from the peak
set -euo pipefail
: "${IMAGE:?}" "${EMBED_MODEL:?}" "${EMBED_REVISION:?}"
[[ "$EMBED_MODEL" =~ ^[A-Za-z0-9._/-]+$ && "$EMBED_REVISION" =~ ^[0-9a-f]{40}$ ]] || { echo "start_image.sh: bad model or revision" >&2; exit 2; }

configs=("$(dirname "$0")"/../core/config/owners/*.toml)  # invented Owners only: any of them will do
owner=$(basename "${configs[0]}" .toml)
name=twin-start
dir=$(mktemp -d)
trap 'docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$dir"' EXIT
sed "/^\[embedding\]/,/^model = /s|^model = .*|model = \"$EMBED_MODEL\"\nrevision = \"$EMBED_REVISION\"|" "${configs[0]}" > "$dir/$owner.toml"
chmod 755 "$dir" && chmod 644 "$dir/$owner.toml"  # read by the image's `twin` user

cmd=()  # empty: the image's own CMD
if [[ "${MEASURE:-}" == "1" ]]; then
  cmd=(python -c 'import uvicorn
from splinter.twin import serve
load = serve.embedder_for
def loaded(config):
    embedder = load(config)
    print("embedded one text:", embedder.embed(["what did we plan for the weekend?"], query=True).shape, flush=True)
    return embedder
serve.embedder_for = loaded
uvicorn.run(serve.build_app(), host="0.0.0.0", port=8080)')
fi

if [[ "${MEASURE:-}" == "1" ]]; then
  sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
fi
docker run -d --name "$name" --network none --memory 8g --memory-swap 8g --cpus 2 \
  -v "$dir:/etc/splinter/owners:ro" \
  -e SPLINTER_OWNER_ID="$owner" -e SPLINTER_REQUIRE_EMBEDDING_PIN=1 -e SUPABASE_URL=https://example.supabase.co \
  -e DATABASE_URL=postgresql://db.invalid/postgres -e ANTHROPIC_API_KEY=dummy \
  "$IMAGE" ${cmd[@]+"${cmd[@]}"} >/dev/null

healthy=
for _ in $(seq 150); do
  if docker exec "$name" python -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8080/healthz", timeout=5)' 2>/dev/null; then
    healthy=1; break
  fi
  [[ "$(docker inspect -f '{{.State.Running}}' "$name")" == "true" ]] || break
  sleep 2
done
docker logs "$name"
if [[ -z "$healthy" ]]; then
  echo "start_image.sh: the service did not become healthy (out of memory: $(docker inspect -f '{{.State.OOMKilled}}' "$name"))" >&2
  exit 1
fi
docker logs "$name" 2>/dev/null | grep '"event": "service_started"' >/dev/null || { echo "start_image.sh: no service_started event" >&2; exit 1; }
if peak=$(docker exec "$name" cat /sys/fs/cgroup/memory.peak 2>/dev/null); then
  echo "peak memory of the container: $((peak / 1048576)) MiB, with the files it was the first to read"
  docker exec "$name" awk '$1 == "anon" || $1 == "file" || $1 == "file_mapped" {printf "memory now, %s: %d MiB\n", $1, $2 / 1048576}' /sys/fs/cgroup/memory.stat
else
  docker stats --no-stream --format 'memory now (no cgroup v2 peak here): {{.MemUsage}}' "$name"
fi
