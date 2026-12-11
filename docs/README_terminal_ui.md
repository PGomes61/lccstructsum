# StrucSum — monitor de terminal v1.3

Interface externa em Rich e psutil para o avaliador v2. Não altera `evaluator_v2.py`, `evaluate_v2.sh`, o Containerfile, os modelos, protocolos ou resultados científicos. O monitor invoca o wrapper Podman original e interpreta suas linhas de progresso. Requer Linux e Python 3.10+ no host. Não é necessário reconstruir a imagem.

## Instalar na raiz do projeto (branch feat/evaluation-v2)

Extraia o ZIP na raiz do repositório. Se estiver atualizando da v1.2, substitua somente terminal_ui.py, test_terminal_ui.py, README_terminal_ui.md e preview_terminal.txt. A prévia preview_themes.html é opcional. Nenhuma dependência nova. Não substitua o avaliador existente.

```bash
python3 -m venv .venv-ui
.venv-ui/bin/python -m pip install -r requirements-ui.txt
chmod +x evaluate_v2_ui.sh
```

Se `venv` estiver indisponível no Ubuntu/Debian, instale o pacote `python3-venv` correspondente ao Python do host. Não use sudo pip. Ignore `.venv-ui/` no Git (por exemplo em `.git/info/exclude`, somente local). Os logs ficam em `results/terminal_logs/` e não devem ser versionados.

## Primeiro teste: cache existente

```bash
./evaluate_v2_ui.sh --ui rich \
    --run-dir results/piloto_v2 \
    --metrics rouge bertscore bertscore_full \
    --device cpu --threads 4
```

Esperado: 297 registros reutilizados, 0 novos, 0 pendentes, se o ambiente e os protocolos continuarem iguais aos da avaliação anterior. O dashboard pode finalizar muito rapidamente, pois não há cálculo neural novo. O cache continua sujeito às verificações de integridade do avaliador original.

## Teste visual com cálculo real e diretório separado

```bash
./evaluate_v2_ui.sh --ui rich \
    --run-dir results/piloto_v2 \
    --output-dir results/piloto_v2/teste_interface_v11 \
    --metrics rouge bertscore bertscore_full \
    --device cpu --threads 4 --limit 2
```

Esperado: 6 registros (2 por família) novos na primeira execução em diretório vazio. Repetir o mesmo comando reaproveita os 6. Para avaliar uma interrupção, use outro diretório de teste e mais documentos, pressione Ctrl+C e repita o comando idêntico após confirmar o encerramento. Não execute dois processos sobre o mesmo diretório de avaliação.

## Modos

- `--ui auto` (padrão): Rich em terminal interativo, plain caso contrário.
- `--ui rich`: dashboard; volta a plain se não houver TTY ou Rich.
- `--ui plain`: saída tradicional, ideal para `tee` ou redirecionamento.
- `--ui quiet`: resumos das etapas, erros reconhecidos e conclusão; detalhes no log.
- `--ui-no-gpu`: desativa consulta opcional a `nvidia-smi`.
- `--ui-log caminho.log`: nome explícito de um log novo; não sobrescreve logs anteriores.
- `--ui-help`: ajuda do monitor. `--help`: ajuda do avaliador original.

Os demais argumentos são encaminhados ao wrapper original. A interface não exige TTY dentro do container. CPU/RAM são totais do host e GPU/VRAM (se houver `nvidia-smi`) também; não representam uso exclusivo do avaliador. ETA da fase corrente é uma estimativa baseada nos tempos recentes de registros novos; futuras recuperações de cache são desconhecidas. Uma família de métricas é uma unidade de progresso, não uma pontuação individual. Os números por corpus e método contam registros processados, inclusive cache. A ausência de telemetria não impede a avaliação.

Cada execução grava um log textual e um `.log.jsonl` com eventos, progresso e código de saída. A interface repassa SIGINT/SIGTERM/SIGHUP ao wrapper original, que usa `exec podman run`; o salvamento/retomada continua sob responsabilidade do avaliador. Ctrl+C aguarda o encerramento; em caso de falha, consulte o log e `podman ps` antes de retomar. O monitor não substitui o validador científico nem o manifesto final.

## Testes realizados no ambiente de desenvolvimento

```bash
.venv-ui/bin/python -m unittest -v test_terminal_ui
```

- Testes de contagem, eventos duplicados, renderização em três tamanhos e encaminhamento de argumentos.
- Teste automatizado com processo simulado: interrupção por SIGINT, retomada, cache, falha, saída sem TTY e proteção contra sobrescrita de log.
- Replay das 297 linhas reais de progresso do piloto em pseudo-TTY com Rich (sem recálculo científico).
- Execução real de `evaluator_v2.py --report-only` sobre uma cópia do piloto, via monitor, em pseudo-TTY: os quatro CSVs e o manifesto conservaram os mesmos hashes SHA-256.
- Tentativa de execução com todas as métricas no ambiente de desenvolvimento encontrou ausência do pacote científico `rouge-score`; por isso, a integração real com a imagem Podman e os pesos do RoBERTa ainda precisa ser verificada no notebook. Não houve mudança nas dependências científicas para contornar essa limitação.

`preview_terminal.txt` apresenta o dashboard obtido da reprodução offline do log real; não é uma medição ao vivo. Não inclui dados fictícios de recursos.

## Refinamentos v1.1

A largura do dashboard foi limitada a 120 colunas; o layout compacto continua disponível para terminais pequenos. O painel mostra o recorte de resumos e documentos efetivamente selecionado, barras de CPU/RAM, contagens por corpus e método com denominadores derivados do escopo validado e ritmo recente por família (registros novos/min, não resumos únicos/min). Os denominadores são opcionais e só aparecem quando a leitura do manifesto e dos resultados de inferência coincide com os totais confirmados pelo avaliador; grupos fora do recorte são identificados. As barras sem total não pulsam depois de falha ou interrupção. O último registro concluído é informado; não se tenta adivinhar o registro em processamento. Nenhum resultado científico é modificado.

A v1 já foi testada no notebook com 297 registros reutilizados e 30 novos. A v1.1 foi testada no ambiente de desenvolvimento com renderização, escopo parcial e subprocesso simulado; ainda deve ser conferida no terminal do usuário.


## Refinamentos v1.2 — redimensionamento

O modo Rich abre uma tela alternativa (`Live(screen=True)`), redesenhada com as dimensões atuais a cada atualização. A tela alternativa não é mantida no histórico do terminal. Ao encerrar, o monitor restaura a tela normal e imprime um único relatório estático, limitado a 100 colunas, com margem de duas colunas para reduzir quebras automáticas. A interface em execução continua limitada a 120 colunas. O modo compacto considera largura e altura; janelas muito pequenas apresentam apenas os dados essenciais. Em terminais pequenos, detalhes permanecem nos logs. O relatório já impresso no histórico não é uma interface dinâmica: se a janela for reduzida para uma largura inferior à do relatório, o emulador ainda pode reorganizar as linhas. Nesse caso, repita o comando (o cache existente será reutilizado).

### Validação v1.2

- Seis testes automatizados aprovados, incluindo as regressões da v1.1, limites de largura/altura e um teste Linux em pseudo-TTY que altera a janela durante o processamento (200×50 → 78×23 → 48×12 → 130×40). O teste verifica abertura e fechamento da tela alternativa, relatório final único e contagens persistidas no log.
- Verificação adicional das dimensões do layout com vários tamanhos de terminal, incluindo duas GPUs simuladas.
- Nenhuma modificação nos arquivos científicos, no wrapper Podman original ou nas dependências.
- A aparência no emulador de terminal específico do notebook ainda deve ser confirmada. A v1.1 já foi executada pelo usuário com sucesso, inclusive reutilizando os 30 registros do teste.

Teste a v1.2 em modo janela com o mesmo comando já utilizado, `--output-dir results/piloto_v2/teste_interface_v1 --limit 10`; devem ser reutilizados os 30 registros existentes. Para observar a adaptação enquanto o cálculo acontece, use um diretório novo, por exemplo `--output-dir results/piloto_v2/teste_interface_v12`, com os demais parâmetros idênticos, e altere o tamanho da janela durante a execução. Não apague o cache anterior.


## Refinamentos v1.3 — temas

`--theme auto` (padrão), `--theme dark` e `--theme light` selecionam as cores do Rich, tanto na tela alternativa quanto no relatório final. Não alteram o fundo, fonte ou perfil do emulador. A seleção vale para a execução atual; se mudar o tema do terminal, execute novamente com a opção adequada. Exemplo:

```bash
./evaluate_v2_ui.sh --ui rich --theme dark \
    --run-dir results/piloto_v2 \
    --output-dir results/piloto_v2/teste_interface_v12 \
    --metrics rouge bertscore bertscore_full \
    --device cpu --threads 4 --limit 10
```

Repita com `--theme light` ou `--theme auto`, mantendo o mesmo diretório e limite para reutilizar os 30 registros do teste v1.2. O monitor consome o argumento `--theme` antes de chamar o avaliador. Não é parte do protocolo científico. Os modos plain e quiet não são afetados. O evento inicial no JSONL registra `theme_requested` e `theme_resolved` (null quando Rich não for utilizado).

O modo auto consulta a variável opcional `COLORFGBG` como heurística para o fundo. Se ausente ou inválida, usa a paleta nativa do terminal, com títulos e texto secundário na cor padrão do primeiro plano. Não consulta o terminal por OSC nem tenta adivinhar um fundo RGB arbitrário; perfis ANSI personalizados podem divergir da heurística. Para contraste previsível, escolha dark ou light explicitamente conforme o fundo. Cores RGB podem ser aproximadas por terminais sem truecolor; `NO_COLOR` continua sob controle do Rich.

A v1.2 já foi executada com sucesso no notebook (30 registros novos, 0 erros). Na v1.3 foram aprovados oito testes automatizados, incluindo seleção/detecção de tema, renderização com cores em três tamanhos e estados de execução, redimensionamento em pseudo-TTY, cache, interrupção e retomada simuladas, e encaminhamento de argumentos sem enviar `--theme` ao avaliador. Nenhum arquivo científico foi alterado. O contraste no perfil específico do notebook ainda precisa de inspeção visual. A prévia HTML mostra as duas paletas renderizadas pelo Rich a partir de um replay offline do log real dos 297 registros reutilizados do piloto, sem telemetria ao vivo.
