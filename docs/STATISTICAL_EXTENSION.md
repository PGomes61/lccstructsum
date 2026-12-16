# Extensão estatística v1.0

Implementa os contrastes e famílias do protocolo `docs/STATISTICAL_PROTOCOL.md` sem substituir `statistical_analysis.py` ou `analyze.sh`. A replicação é parcial: identidade dos dados públicos confirmada, implementação original do avaliador e ambiente privado não comprovados. Não interpretar superioridade a partir dos diagnósticos anteriores.

## Execução

Na raiz de `lccstructsum`, após extrair os quatro arquivos deste pacote:

```bash
chmod +x analyze_extension.sh
./analyze_extension.sh --run-dir results/completo_v1
```

Utiliza o container já existente `strucsum-eval:v1.2`, somente CPU; não usa LM Studio nem recalcula métricas. Alternativa com NumPy instalado: `python3 statistical_extension.py --run-dir results/completo_v1`. O módulo exige os 200 documentos de IDs 0–199 por corpus, o manifesto original, avaliação completa das três famílias, chaves e escalas consistentes e protocolo de avaliação esperado. Não audita novamente os textos ou jobs. Não substitui resultados existentes; para repetir, use `--output results/completo_v1/statistical_analysis/extension_v1_recheck`.

Teste no mesmo container:

```bash
podman run --rm --pull=never --userns=keep-id \
  -v "$PWD:/app:ro" --workdir /app --entrypoint python \
  strucsum-eval:v1.2 -m unittest discover -s tests -p 'test_statistical_extension.py' -v
```

O modo `--evaluation-zip ARQUIVO --output DIRETORIO` é apenas para análise de um arquivo de avaliação exportado: verifica os três arquivos de avaliação, mas não possui o manifesto de inferência independente; registra essa limitação. No laboratório/notebook usar `--run-dir` preferencialmente.

## Método

Contrastes B−A: fixo−Vanilla, antes−fixo, depois−fixo, chi−fixo, depois−antes. Coorte comum das cinco condições; todos os pares disponíveis como sensibilidade. Exige todas as cinco métricas para cada inferência válida (não aceita avaliação parcial). ROUGE-2, ROUGE-L, BERTScore convencional na família principal (30 testes, dois corpora); ROUGE-Lsum Punkt e BERTScore integral na família complementar exploratória (20 testes). Holm independente por família e por estratégia de coorte. Hipóteses não estimáveis mantêm lugar no ajuste usando p=1 internamente e p ausente na saída. Não imputa falhas.

Diferenças em pontos 0–100. Bootstrap percentil individual de 95%, 20.000 sorteios por documento; inversão bilateral de sinais, exata até 15 pares, 100.000 simulações e correção plus-one acima disso. NumPy PCG64 com semente 42 reiniciada por estatística e contraste (diferente do gerador Python da replicação v1; pequenas diferenças Monte Carlo são esperadas). Cohen dz é média / DP amostral; indefinido se DP=0 ou n<2. Empate |delta| <= 1e-8 pontos. Assimetria amostral ajustada é descritiva, não comprova validade do teste de inversão de sinais. O teste pressupõe independência entre documentos e invariância de sinais sob a nula. ICs não são simultâneos.

## Saídas

`results/completo_v1/statistical_analysis/extension_v1/`:

- `contrasts.csv`: 100 linhas, 50 por coorte; médias, diferenças, IC, p bruto e Holm, tamanho de efeito, vitórias/empates/derrotas e assimetria.
- `paired_differences.csv`: diferenças individuais, IDs e coorte.
- `cohort_sensitivity.csv`: 50 comparações de sensibilidade, deslocamento e inversão de sinal.
- `analysis_manifest.json`: hashes das entradas, saídas e script, cobertura, parâmetros e protocolos.

A análise usa casos observados, não corrige o viés associado ao comprimento dos documentos. Não separa efeito estrutural da variabilidade do LLM. Ausência de rejeição não é prova de igualdade nem de equivalência. Comparações complementares e de sensibilidade são exploratórias. A quantização, o runtime e a configuração completa do servidor original seguem pendentes; não bloqueiam esta análise. Não alterar métricas para aproximar valores do artigo.

Os resultados são locais; não adicionar `results/` ao Git. Versionar os quatro arquivos do pacote após os testes. Não substituir o módulo de replicação anterior.
