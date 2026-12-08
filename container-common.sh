#!/usr/bin/env bash
# Fonte comum aos wrappers.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ $(id -u) == 0 ]]; then
    echo 'Execute como usuário normal (Podman rootless), sem sudo.' >&2
    exit 1
fi

command -v podman >/dev/null || {
    echo 'Podman não está instalado.' >&2
    exit 1
}

for f in config.json config_baseline.json; do
    [[ -f "$f" ]] || {
        echo "Arquivo ausente: $f" >&2
        exit 1
    }
done

[[ -d data ]] || {
    echo 'Pasta data/ ausente.' >&2
    exit 1
}

mkdir -p results

podman_args=(
    --rm
    --userns=keep-id
    --user "$(id -u):$(id -g)"
    --workdir /app
    --env HOME=/tmp
    -v "$PWD/data:/app/data:ro,z"
    -v "$PWD/results:/app/results:rw,z"
    -v "$PWD/config.json:/app/config.json:ro,z"
    -v "$PWD/config_baseline.json:/app/config_baseline.json:ro,z"
)

# Configuração opcional do dataset completo.
if [[ -f config_completo.json ]]; then
    podman_args+=(
        -v "$PWD/config_completo.json:/app/config_completo.json:ro,z"
    )
fi

# Configuração de rede.
case "${STRUCSUM_NETWORK:-default}" in
    default) ;;
    host) podman_args+=(--network=host) ;;
    *)
        echo 'STRUCSUM_NETWORK deve ser default ou host.' >&2
        exit 2
        ;;
esac

if [[ -n ${LM_API_TOKEN:-} ]]; then
    podman_args+=(--env LM_API_TOKEN)
fi
