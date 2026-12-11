# Política de Versionamento e Armazenamento

## 1. Objetivo

Este documento estabelece a política de versionamento do
projeto lccstructsum, separando os recursos necessários à
reprodução dos experimentos dos artefatos produzidos durante
sua execução.

Essa separação busca garantir a organização, a rastreabilidade
e a reprodutibilidade científica do projeto, evitando o
crescimento desnecessário do repositório Git.

## 2. Conteúdo versionado

O repositório GitHub deve armazenar:

- Código-fonte do pipeline de inferência e avaliação.
- Scripts de execução e infraestrutura.
- Configurações experimentais.
- Dependências e definições de containers.
- Datasets utilizados nos experimentos.
- Embeddings associados aos datasets.
- Prompts experimentais selecionados para documentação.
- Scripts de auditoria metodológica.
- Scripts de análise estatística.
- Testes automatizados e validadores.
- Documentação técnica e científica.
- Protocolos experimentais e metodológicos.

O versionamento dos datasets e prompts deve respeitar suas
respectivas licenças e condições de distribuição.

## 3. Conteúdo não versionado

Os seguintes artefatos devem permanecer fora do Git:

- Resumos gerados pelos modelos.
- Respostas brutas das inferências.
- Registros de tentativas de inferência.
- Resultados das métricas de avaliação.
- Resultados das análises estatísticas.
- Resultados das auditorias metodológicas.
- Relatórios gerados automaticamente pelos experimentos.
- Logs de execução.
- Pesos e caches dos modelos.
- Ambientes virtuais Python.
- Arquivos temporários.
- Pacotes ZIP de distribuição.

Os resultados experimentais devem ser armazenados
preferencialmente no diretório results/.

## 4. Organização do projeto

| Diretório | Finalidade | Versionado |
|-----------|------------|------------|
| audits/ | Scripts de auditoria | Sim |
| docs/ | Documentação e metodologia | Sim |
| tests/ | Testes e validadores | Sim |
| data/ | Datasets e embeddings | Sim |
| prompts/ | Prompts experimentais selecionados | Sim |
| results/ | Resultados experimentais | Não |
| .cache/ | Cache dos modelos | Não |
| .venv/ | Ambiente virtual Python | Não |
| .venv-ui/ | Ambiente virtual da interface | Não |

## 5. Armazenamento e backup

Os resultados experimentais possuem valor científico e podem
exigir recursos computacionais significativos para sua
reprodução.

Por isso, devem ser preservados por meio de backups
independentes do repositório Git.

Recomenda-se:

- Manter uma cópia no ambiente de execução.
- Manter pelo menos uma cópia em armazenamento independente.
- Preservar os manifests de execução e avaliação.
- Preservar os resultados originais das inferências.
- Preservar as avaliações e auditorias realizadas.
- Identificar a configuração experimental e o commit
  associados a cada execução.
- Registrar os modelos, versões de dependências e condições
  de execução utilizadas.
- Verificar periodicamente a integridade dos backups.

O GitHub não deve ser utilizado como substituto do backup
dos resultados experimentais.

## 6. Reprodutibilidade científica

A exclusão dos resultados experimentais do versionamento não
elimina a necessidade de preservá-los.

Cada experimento deve possuir informações suficientes para
identificar:

- A versão do código utilizado.
- O dataset e os embeddings empregados.
- O modelo de inferência e sua configuração.
- As condições experimentais.
- Os parâmetros de construção dos grafos.
- As métricas e os protocolos de avaliação.
- As versões das ferramentas de avaliação.
- As sementes aleatórias, quando aplicáveis.
- Os resultados originais e seus manifests.

Os testes de regressão que dependem de resultados anteriores
exigem a recuperação dos respectivos artefatos a partir
dos backups experimentais.

Os resultados devem permanecer disponíveis à equipe para
auditoria, validação e reprodução das análises científicas.

## 7. Procedimento antes de cada commit

Antes de realizar um commit, verificar:

1. A branch atualmente selecionada.
2. Os arquivos modificados.
3. Os arquivos preparados para o commit.
4. A ausência de resultados experimentais entre os novos
   arquivos versionados.
5. A ausência de credenciais, caches, pesos de modelos
   e ambientes virtuais.
6. A aprovação dos testes relacionados às alterações.

Comandos recomendados:

    git branch --show-current
    git status --short
    git diff --cached --stat
    git diff --cached --check
    git ls-files -- results/

O último comando não deve retornar arquivos.

Priorizar a inclusão explícita dos arquivos desejados,
evitando adicionar indiscriminadamente todo o conteúdo
do diretório de trabalho.

## 8. Controle pelo Git

O arquivo .gitignore deve impedir a inclusão acidental de
resultados experimentais e outros artefatos não versionados.

Arquivos anteriormente rastreados devem ser retirados do
índice do Git sem excluir suas cópias locais.

A retirada de um arquivo do rastreamento não implica sua
remoção dos commits anteriores.

Não realizar reescritas do histórico sem planejamento
e comunicação com os demais integrantes do projeto.

## 9. Separação entre código e experimentos

Alterações no código, na infraestrutura e na metodologia
devem ser versionadas por meio de commits identificáveis.

A execução de experimentos não deve, por si só, gerar
alterações no repositório Git.

Os resultados devem permanecer associados à versão do
código responsável por sua geração, permitindo rastrear
sua origem e preservar a validade das análises.
