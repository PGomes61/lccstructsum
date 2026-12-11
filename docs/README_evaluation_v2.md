# StrucSum — Avaliador v2.0

## Escopo

Versão separada de `evaluator.py` e `evaluate.sh`. Não modifica inferências ou avaliações anteriores. Protocolo principal: ROUGE-2 F1, ROUGE-L F1, BERTScore F1 convencional. Complementares: ROUGE-Lsum com Punkt inglês e variante segmentada por nós; experimental: BERTScore integral sem sobreposição. Todas as pontuações em 0–1. A equivalência exata com o protocolo publicado do StrucSum não foi estabelecida. SummaC e testes de inferência estatística formal ficam para etapas posteriores.

## Ambiente

Copie os quatro arquivos para a raiz do projeto, na branch `feat/evaluation-v2`. Use a imagem CPU já existente `strucsum-eval:v1.2`. O wrapper monta o script sem reconstruir a imagem; o cache Hugging Face existente em `.cache/strucsum` é usado em modo offline. O ROUGE exige `punkt_tab` do NLTK já instalado na imagem. Bibliotecas auditadas: rouge-score 0.1.2, NLTK 3.9.1, bert-score 0.3.13, transformers 4.33.3. O script registra as demais versões e a revisão do modelo resolvida no cache. Se faltar um recurso ou houver divergência, interrompe em vez de mudar silenciosamente de configuração.

```bash
chmod +x evaluate_v2.sh
./evaluate_v2.sh --run-dir results/piloto_v2 --validate-only
./evaluate_v2.sh --run-dir results/piloto_v2 --metrics rouge bertscore bertscore_full --device cpu --threads 4 --limit 2
```

O smoke test usa `evaluation_v2_smoke_2`. No piloto, os dois primeiros pares são ArXiv 006 / NAP antes e NAP chi (um não truncado e um truncado). Para o processamento completo:

```bash
./evaluate_v2.sh --run-dir results/piloto_v2 --metrics rouge
./evaluate_v2.sh --run-dir results/piloto_v2 --metrics bertscore --device cpu --threads 4
./evaluate_v2.sh --run-dir results/piloto_v2 --metrics bertscore_full --device cpu --threads 4
python3 tests/validate_evaluation_v2.py --run-dir results/piloto_v2
```

Para retomar, repita o comando interrompido. Cada resultado completo é persistido por métrica e par; a falha interrompe a métrica atual e preserva os resultados. Não execute dois processos no mesmo diretório de saída. O programa verifica a identidade do protocolo, dos dados e do resultado de inferência antes de reutilizar um valor. Se mudar de versão do script, configuração, revisão do modelo ou manifesto, use outro diretório de saída dentro de `results/`. O relatório parcial pode ser recomposto via `--report-only`. Não modifique os arquivos de inferência enquanto os avalia.

## Saídas

`results/piloto_v2/evaluation_v2/`: `per_document.csv` com métricas e diagnósticos, `aggregate.csv` em formato longo por métrica/coorte/corpus/condição, `paired_vs_nap_fixo.csv`, `paired_aggregate.csv`, `evaluation_manifest.json`, `scope.json` e diretórios individuais por métrica com protocolos e pares persistidos. Falhas não recebem zero. `available` usa todos os pares com a métrica disponível; `complete` usa os documentos com todas as condições disponíveis para aquela métrica. Compare métricas entre si na mesma coorte somente após verificar cobertura. BERTScore integral mantém BOS inicial e EOS final com peso zero, elegíveis para alinhamento como no experimento auditado. Reaproveitamento de embeddings integral é limitado por quantidade de sequências (16 por padrão), apenas em memória. A versão convencional utiliza o algoritmo da biblioteca, com batch 1 para salvar cada par.

## Validação de regressão

`validate_evaluation_v2.py` exige os mesmos 99 pares e compara os quatro ROUGE F1 com `audit_rouge/per_document.csv` (tolerância absoluta 1e-10); compara P/R/F1 das duas variantes de BERTScore e diagnósticos de tokens com `compare_bertscore_full/per_document.csv` (tolerância absoluta 1e-5 para métricas). Gera `regression_validation.json`. Pode validar métricas isoladas com `--metrics rouge`, por exemplo. Não use o validador do piloto no dataset completo.

## Testes realizados na entrega

Sintaxe dos scripts, leitura e hashes dos dados reais do piloto, 99 de 100 inferências válidas, exclusão do ArXiv 028/NAP antes, salvamento/retomada após falha simulada na terceira avaliação, reaproveitamento das 99 avaliações simuladas e coorte de 19 documentos. As bibliotecas ROUGE e BERTScore e os pesos não estão disponíveis no ambiente de preparação; a execução numérica real e a regressão permanecem pendentes. Nenhum arquivo anterior foi alterado. A branch remota não foi modificada.
