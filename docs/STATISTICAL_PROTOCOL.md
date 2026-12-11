# Protocolo estatístico v1.0 — lccstructsum

## Escopo e sequência

Protocolo acordado após a análise exploratória do piloto e antes de examinar
as métricas do conjunto completo. Não é uma pré-inscrição anterior ao piloto.
A unidade de análise é o documento; ArXiv e PubMed são analisados separadamente.
Cada corpus completo contém 200 documentos, submetidos às cinco condições.

1. Validar a replicação (Vanilla e NAP fixo) e comparar com a Tabela 2 do
   StrucSum v2: https://arxiv.org/pdf/2505.22950v2.
2. Investigar e documentar divergências antes de interpretar limiares dinâmicos.
3. Analisar a extensão com os contrastes e famílias definidos abaixo.

Não ajustar parâmetros somente para aproximar os números publicados. A
referência externa é diagnóstica, não um teste formal de equivalência. A
identidade da amostra, a equivalência do avaliador, a quantização e a
infraestrutura de inferência do artigo não estão integralmente comprovadas.

## Referência externa (Tabela 2, LLaMA3-70B)

Escala de 0 a 100, pontos; diferença = NAP fixo menos Vanilla.

| Corpus | Métrica | Vanilla | NAP fixo | Diferença |
|---|---|---:|---:|---:|
| ArXiv | ROUGE-2 | 13,67 | 13,74 | +0,07 |
| ArXiv | ROUGE-L | 31,32 | 32,09 | +0,77 |
| ArXiv | BERTScore | 82,68 | 84,12 | +1,44 |
| PubMed | ROUGE-2 | 16,14 | 16,44 | +0,30 |
| PubMed | ROUGE-L | 34,21 | 35,30 | +1,09 |
| PubMed | BERTScore | 85,21 | 85,18 | -0,03 |

O diagnóstico usa todos os pares válidos Vanilla/NAP fixo, independentemente
da validade dos outros métodos. Para cada corpus e métrica principal, reportar
as médias nos mesmos documentos, delta local, delta publicado, desvios
absolutos (local menos artigo) e desvio do delta. Reportar cobertura e
intervalo bootstrap local do delta. A inclusão do delta publicado nesse
intervalo é apenas um indicador descritivo: ignora a incerteza do artigo e
não prova equivalência. Não há margem numérica de aceitação estabelecida.
A inversão de sinal de efeitos pequenos isoladamente não determina erro.

Revisar amostra, segmentação, referências, embeddings, limiares (0,6 ArXiv,
0,7 PubMed), prompts, modelo, quantização, template, contexto, truncagem,
parâmetros de geração, quantidade/ordem de nós, variantes ROUGE, BERTScore,
agregação e falhas. Classificar a replicação manualmente e registrar as
limitações e a justificativa antes da etapa de extensão. Se houver erro
comprovado, corrigir com registro de versão e preservar a execução original.

## Análise principal e complementar (etapa posterior)

Contrastes orientados B menos A: NAP fixo - Vanilla; NAP antes - NAP fixo;
NAP depois - NAP fixo; NAP chi - NAP fixo; NAP depois - NAP antes.
Métricas principais: ROUGE-2 F1, ROUGE-L F1, BERTScore F1 convencional.
Complementares exploratórias: ROUGE-Lsum F1 (Punkt) e BERTScore F1 integral.
BERTScore integral é análise de sensibilidade à truncagem. SummaC, FactCC
e G-Eval não fazem parte deste protocolo.

A análise principal dos contrastes usa uma coorte comum aos cinco métodos
com as três métricas principais disponíveis, por corpus. Para complementares,
usar coorte comum com as métricas correspondentes; explicitar cobertura e
realizar comparações de variantes em coortes coincidentes. Repetir os
contrastes como sensibilidade usando todos os pares disponíveis. Não imputar
falhas como zero. Reportar falhas por corpus e condição; a exclusão pode
introduzir viés. A análise diagnóstica da replicação é separada da família
inferencial e pode ter mais pares do que a coorte comum.

Para cada contraste, computar diferenças pareadas em pontos (0–100), média,
mediana, desvio padrão amostral, Cohen d_z (média dividida pelo desvio padrão),
vitórias/empates/derrotas. Empate numérico: |delta| <= 1e-8 pontos (não é uma
margem de relevância prática). d_z indefinido quando o desvio é zero ou n<2.

IC individual de 95%: bootstrap percentil, 20.000 reamostragens de documentos
com reposição; interpolação linear dos quantis. Não são ICs simultâneos.
Teste bilateral de inversão de sinais: estatística |média das diferenças|,
exato até 15 pares; acima disso, 100.000 sorteios uniformes de sinais e
p=(extremos+1)/(100.000+1). Semente 42. Não estimar IC ou p com menos de dois
pares. O teste pressupõe independência entre documentos e invariância da
distribuição sob inversão de sinais na hipótese nula (por exemplo simetria).
Inspecionar assimetria e dependência e explicitar limitações; não tratar
pareamento sozinho como justificativa da validade do teste.

Holm com alfa 0,05: uma família de 30 testes principais (2 corpora x 5
contrastes x 3 métricas); outra de 20 complementares, exploratória.
Sensibilidades serão identificadas como tais e não substituirão a análise
principal. Não declarar significância a partir de valores-p brutos da etapa
diagnóstica. Hipóteses não estimáveis serão registradas e não reduzirão
silenciosamente o número planejado de testes (usar p=1 para o ajuste, sem
reportar esse valor como p observado).

## Implementação atual: somente diagnóstico da replicação

Na raiz: `bash analyze.sh --run-dir results/piloto_v2 --mode pilot`.
Para o conjunto completo, somente após auditoria e avaliação:
`bash analyze.sh --run-dir results/extensao_completo --mode full`
(substituir o diretório pelo caminho real da execução).

O script exige manifests e CSV do avaliador v2, sem smoke, com 10 ou 200
documentos por corpus conforme modo. Valida hashes do manifesto de execução,
identidade de chaves, escala, configuração, limiares e cobertura dos pares
Vanilla/NAP fixo. Recusa métricas principais incompletas nessas condições.
Não recalcula nem modifica métricas. Usa apenas biblioteca padrão Python.

Saídas em `<run-dir>/statistical_analysis/replication_v1/`:
`baseline_comparison.csv`, `paired_differences.csv`, `analysis_manifest.json`.
Valores-p brutos são diagnósticos; Holm e a análise dos limiares ainda não
estão implementados nesta entrega. Não há aprovação automática da replicação.
As saídas são locais e devem seguir docs/VERSIONING_POLICY.md.

Teste: `python3 -m unittest discover -s tests -p 'test_statistical_analysis.py' -v`.
